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

import isaaclab.utils.math as math_utils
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


def below_floor(
    env: ManagerBasedRLEnv,
    minimum_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when the drone sinks below a floor plane.

    team1's ``hit_floor`` (``drone_pos[..., 2] < 0.5``) is a pure height test,
    deliberately independent of contact: it fires as the drone descends into
    the ground rather than on the bounce, so the episode ends on the mistake
    and not on its aftermath. Height is measured in the environment-local
    frame, which every Q2 map anchors at the launch pad.

    Args:
        env: The RL environment instance.
        minimum_height: Floor height in meters, in the env-local frame.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Boolean tensor of shape ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    height = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return height < minimum_height


def gate_missed(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Terminate when the drone crosses the target gate's plane OUTSIDE its opening.

    In team1's design going around a gate is a crash, not a diagnostic
    (``passed_gate_outside`` is a member of ``crashed``), and it is the second
    most expensive one at -30. That closes the escape hatch the 106B reward
    leaves open, where progress can be farmed by charging the gate plane and
    blowing past the frame; the 106B lineage could afford to leave misses
    unpunished only because its ``progress`` term was the sole threading
    incentive on a 6-gate descent.
    """
    return env.command_manager.get_term(command_name).gate_missed


def reverse_gate_crossing(
    env: ManagerBasedRLEnv, command_name: str, exempt_gates: tuple[int, ...] = ()
) -> torch.Tensor:
    """Terminate when the drone crosses ANY gate's plane backwards.

    team1's ``went_backward``: for every gate on the track, fire if the drone
    was in front of its plane last step and behind it this step while inside
    the frame's span. Checking all gates rather than only the last one passed
    is what makes an overshoot-and-return unprofitable everywhere on the
    course, not just at the gate that happens to be current -- the U-turn
    pattern that :func:`~drone_racer.mdp.rewards.backtrack_penalty` can only
    tax per-step, this ends outright.

    ``exempt_gates`` lists track indices that are not physical: the physical
    course's shadow gates (``virtual: true``, invisible and collider-free) are
    reward targets only, and a tight turnaround passes close behind their
    planes, so crossing one backwards is neither a crash nor a way to farm
    credit (credit only goes to the current target).
    """
    cmd = env.command_manager.get_term(command_name)
    gate_pos = cmd._gate_center_w(cmd.track.data.object_link_pos_w[cmd.env_ids])  # (N, G, 3)
    gate_quat = cmd.track.data.object_quat_w[cmd.env_ids]                         # (N, G, 4)
    n, num_gates = gate_pos.shape[0], gate_pos.shape[1]

    # Previous and current positions transform through the same inverse gate
    # rotations, so stack them and pay for one quat_apply over 2*N*G points.
    quat_inv = math_utils.quat_inv(gate_quat.reshape(-1, 4))
    rel = torch.stack([cmd.previous_pos, cmd.robot.data.root_pos_w]).unsqueeze(2) - gate_pos
    local = math_utils.quat_apply(
        quat_inv.expand(2, -1, -1).reshape(-1, 4), rel.reshape(-1, 3)
    ).reshape(2, n, num_gates, 3)
    prev_local, curr_local = local[0], local[1]

    crossed_back = (prev_local[..., 0] > 0.0) & (curr_local[..., 0] < 0.0)
    within_frame = (curr_local[..., 1].abs() < cmd.cfg.gate_outer_half_width) & (
        curr_local[..., 2].abs() < cmd.cfg.gate_outer_half_height
    )
    hit = crossed_back & within_frame
    if exempt_gates:
        hit[:, list(exempt_gates)] = False
    return hit.any(dim=1)
