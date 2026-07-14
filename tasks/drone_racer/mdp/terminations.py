# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""MDP termination conditions for drone racing.

Provides termination functions that end episodes when the drone exceeds
safety boundaries relative to its target gate position.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def flyaway(
    env: ManagerBasedRLEnv,
    distance: float,
    command_name: str | None = None,
    target_pos: list | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when the drone is too far from its target position.

    Computes the L2 distance between the drone and the current target (either
    the active gate command or a fixed world position). Returns ``True`` for
    environments where the distance exceeds the threshold.

    Args:
        env: The RL environment instance.
        distance: Maximum allowed distance in meters before termination.
        command_name: Name of the command term providing the target gate pose.
            Required when ``target_pos`` is ``None``.
        target_pos: Optional fixed target ``[x, y, z]`` in local env frame.
            When provided, overrides the command-based target.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Boolean tensor of shape ``(num_envs,)``. ``True`` where the episode
        should be terminated.
    """
    asset: RigidObject = env.scene[asset_cfg.name]

    if target_pos is None:
        target_pos = env.command_manager.get_term(command_name).command[:, :3]
        target_pos_tensor = target_pos[:, :3]
    else:
        target_pos_tensor = (
            torch.tensor(target_pos, dtype=torch.float32, device=asset.device).repeat(env.num_envs, 1)
            + env.scene.env_origins
        )

    distance_tensor = torch.linalg.norm(asset.data.root_pos_w - target_pos_tensor, dim=1)
    return distance_tensor > distance


class stalled(ManagerTermBase):
    """Early-stop episodes that make no progress toward the target gate.

    Ported from the 106B DroneRaceQ1 stall early-stop: the counter resets
    whenever the target gate changes or the drone improves its distance to
    the gate by at least ``progress_eps`` relative to the last checkpoint;
    otherwise it increments, and the episode terminates after
    ``no_progress_steps`` consecutive stalled control steps (400 steps = 4 s
    at 100 Hz in the original config). Pair with an ``is_terminated_term``
    reward for the stall penalty.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._no_progress_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._reference_distance = torch.full((env.num_envs,), float("inf"), device=env.device)
        self._prev_gate_idx = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._no_progress_steps[env_ids] = 0
        self._reference_distance[env_ids] = float("inf")
        self._prev_gate_idx[env_ids] = -1

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        no_progress_steps: int = 400,
        progress_eps: float = 0.05,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        asset: RigidObject = env.scene[asset_cfg.name]
        cmd = env.command_manager.get_term(command_name)

        target_pos = cmd.command[:, :3]
        distance = torch.norm(asset.data.root_pos_w - target_pos, dim=1)

        gate_idx = cmd.next_gate_idx.long()
        gate_changed = gate_idx != self._prev_gate_idx
        self._prev_gate_idx = gate_idx.clone()

        # The command pose updates one step AFTER the gate index advances, so
        # the distance measured on the change step still refers to the old
        # gate. Invalidate the reference on the change step and re-anchor on
        # the following step, when `distance` is to the new gate — otherwise
        # the anchor is the ~0.5 m old-gate distance and the counter runs
        # uninterrupted across the whole next leg (spurious stall right after
        # a successful pass).
        pending_anchor = torch.isinf(self._reference_distance)
        made_progress = (self._reference_distance - distance) > progress_eps
        reset_counter = gate_changed | made_progress | pending_anchor

        self._no_progress_steps = torch.where(
            reset_counter,
            torch.zeros_like(self._no_progress_steps),
            self._no_progress_steps + 1,
        )
        self._reference_distance = torch.where(
            gate_changed,
            torch.full_like(distance, float("inf")),
            torch.where(made_progress | pending_anchor, distance, self._reference_distance),
        )

        if no_progress_steps <= 0:
            return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        return self._no_progress_steps >= no_progress_steps


def track_complete(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Terminate once the last gate of a point-to-point track has been passed.

    Requires the gate command to run with ``loop_track=False`` (the flag that
    latches :attr:`GateTargetingCommand.track_completed`). Mirrors the 106B
    env's ``track_completed`` terminal condition.
    """
    return env.command_manager.get_term(command_name).track_completed
