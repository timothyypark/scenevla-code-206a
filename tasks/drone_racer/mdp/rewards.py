# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""MDP reward functions for drone racing.

Provides reward terms based on position error, gate progress, gate passage,
heading alignment, and angular velocity penalties.

Perf notes:
- All reward functions use batched PyTorch tensor ops (no Python loops over envs).
- torch.jit.script is not applied because these functions access env/asset
  Python objects that are not scriptable. The torch ops themselves are already
  fused GPU kernels.
- Functions receiving a fixed ``target_pos`` list allocate a tensor each call
  via torch.tensor().repeat(). This is acceptable because (a) the fixed-target
  code path is only used during debugging/hover tasks, not racing, and (b) the
  allocation is O(num_envs) which is small relative to the GPU kernel cost.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def pos_error_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_pos: list | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Squared L2 position error between the drone and its target.

    Computes ``sum((pos - target)^2)`` per environment. Suitable as a
    quadratic penalty term in the reward function.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        target_pos: Optional fixed target ``[x, y, z]`` in local env frame.
            When provided, overrides the command-based target.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Scalar squared error per environment. Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]

    if target_pos is None:
        target_pos = env.command_manager.get_term(command_name).command
        target_pos_tensor = target_pos[:, :3]
    else:
        target_pos_tensor = (
            torch.tensor(target_pos, dtype=torch.float32, device=asset.device).repeat(env.num_envs, 1)
            + env.scene.env_origins
        )

    return torch.sum(torch.square(asset.data.root_pos_w - target_pos_tensor), dim=1)


def pos_error_tanh(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str | None = None,
    target_pos: list | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Tanh-shaped position proximity reward.

    Returns ``1 - tanh(distance / std)``, yielding a value near 1.0 when the
    drone is close to the target and decaying smoothly toward 0.0 at larger
    distances. The ``std`` parameter controls the decay width.

    Args:
        env: The RL environment instance.
        std: Standard deviation controlling the tanh decay width in meters.
        command_name: Name of the command term providing the target gate pose.
            Required when ``target_pos`` is ``None``.
        target_pos: Optional fixed target ``[x, y, z]`` in local env frame.
            When provided, overrides the command-based target.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Proximity reward in [0, 1] per environment. Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]

    if target_pos is None:
        target_pos = env.command_manager.get_term(command_name).command
        target_pos_tensor = target_pos[:, :3]
    else:
        target_pos_tensor = (
            torch.tensor(target_pos, dtype=torch.float32, device=asset.device).repeat(env.num_envs, 1)
            + env.scene.env_origins
        )

    distance = torch.norm(asset.data.root_pos_w - target_pos_tensor, dim=1)
    return 1 - torch.tanh(distance / std)


def progress(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Frame-to-frame progress toward the target gate.

    Positive when the drone moves closer to the gate between consecutive
    steps, negative when it moves away. Computed as the difference in
    L2 distance: ``prev_distance - current_distance``.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Signed distance delta per environment (m). Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]

    target_pos = env.command_manager.get_term(command_name).command[:, :3]
    previous_pos = env.command_manager.get_term(command_name).previous_pos
    current_pos = asset.data.root_pos_w

    prev_distance = torch.norm(previous_pos - target_pos, dim=1)
    current_distance = torch.norm(current_pos - target_pos, dim=1)

    return prev_distance - current_distance


def gate_passed(
    env: ManagerBasedRLEnv,
    command_name: str | None = None,
) -> torch.Tensor:
    """Discrete reward/penalty for gate passage events.

    Returns +1 when the drone passes through the gate correctly, -1 when
    it crosses the gate plane but misses the opening, and 0 otherwise.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term tracking gate passage state.

    Returns:
        Reward signal in {-1, 0, +1} per environment. Shape: ``(num_envs,)``.
    """
    missed = (-1.0) * env.command_manager.get_term(command_name).gate_missed
    passed = (1.0) * env.command_manager.get_term(command_name).gate_passed
    return missed + passed


def lookat_next_gate(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Exponential heading alignment reward toward the next gate.

    Computes the angle between the drone's body x-axis (forward direction)
    and the vector pointing to the next gate, then returns
    ``exp(-angle / std)`` so that perfect alignment yields 1.0.

    Args:
        env: The RL environment instance.
        std: Decay rate (radians) for the exponential shaping.
        command_name: Name of the command term providing the target gate pose.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Heading reward in (0, 1] per environment. Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]

    drone_pos = asset.data.root_pos_w
    drone_att = asset.data.root_quat_w
    next_gate_pos = env.command_manager.get_term(command_name).command[:, :3]

    vec_to_gate = math_utils.normalize(next_gate_pos - drone_pos)
    # Perf note: expand() is a zero-copy view, so re-creating the base tensor
    # each call costs only the torch.tensor() kernel launch (~0.5us on GPU).
    # Caching would save that but adds state management complexity — not worth it
    # since the quat_apply and normalize dominate at ~5-10us each.
    x_axis = torch.tensor([1.0, 0.0, 0.0], device=asset.device).expand(env.num_envs, 3)
    drone_x_axis = math_utils.normalize(math_utils.quat_apply(drone_att, x_axis))

    dot = (drone_x_axis * vec_to_gate).sum(dim=1).clamp(-1.0, 1.0)
    angle = torch.acos(dot)
    return torch.exp(-angle / std)


def ang_vel_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Squared L2 penalty on body-frame angular velocity.

    Penalises excessive rotation rates to encourage smoother flight.

    Args:
        env: The RL environment instance.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Sum of squared angular velocity components per env. Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b), dim=1)


# ---------------------------------------------------------------------------
# 106B-ported reward terms (AI Grand Prix Q1 shaping)
#
# These reproduce the reward that trained the successful Q1 policy in the
# 106B project (cfg/task/DroneRaceQ1.yaml + drone_race.py):
#   progress (clamped, potential-based) + gate passage scaled by gate index
#   + upright + spin penalty + effort penalty
#   + closing-speed-gated alignment + crash/stall penalties (via is_terminated
#   weights on the corresponding termination terms).
# ---------------------------------------------------------------------------

def progress_clamped(
    env: ManagerBasedRLEnv,
    command_name: str,
    clamp: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Frame-to-frame progress toward the target gate, clamped to ``±clamp``.

    The clamp bounds the reward spike when the target gate switches after a
    passage (the distance jump would otherwise leak into progress).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name)
    target_pos = cmd.command[:, :3]
    prev_distance = torch.norm(cmd.previous_pos - target_pos, dim=1)
    current_distance = torch.norm(asset.data.root_pos_w - target_pos, dim=1)
    return (prev_distance - current_distance).clamp(-clamp, clamp)


def gate_passed_scaled(
    env: ManagerBasedRLEnv,
    command_name: str,
) -> torch.Tensor:
    """Gate-passage bonus scaled by the 1-indexed count of gates passed.

    Later gates pay more, so finishing the track is strictly the
    highest-reward event (106B `reward_gate_passage * gate_idx` design).
    """
    cmd = env.command_manager.get_term(command_name)
    passed = cmd.gate_passed.float()
    return passed * cmd.gates_passed_count.float().clamp_min(1.0)


def gate_missed_penalty(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """1.0 on the step the drone crosses the target gate's plane but MISSES the opening.

    Closes the progress-farming escape hatch on descending tracks: without this,
    a policy can fly toward each gate (earning the potential-based ``progress``
    reward) and blow past its plane outside the 1.5 m opening at no cost. Pairs
    with a negative weight so threading the opening (which instead fires the
    ``gate_passed`` bonus) is strictly preferred to skimming past it.
    """
    return env.command_manager.get_term(command_name).gate_missed.float()


def upright(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Uprightness shaping: ``up_z + 1`` in ``[0, 2]`` (106B reward_up)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    rotmat = math_utils.matrix_from_quat(asset.data.root_quat_w)
    return rotmat[:, 2, 2] + 1.0


def ang_vel_l2_clamped(
    env: ManagerBasedRLEnv,
    clamp: float = 20.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Squared angular velocity, clamped (106B reward_spin uses clamp 20)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b), dim=1).clamp_max(clamp)


def action_effort_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Mean squared raw action (106B reward_effort)."""
    return env.action_manager.action.square().mean(dim=-1)


def alignment_speed_gated(
    env: ManagerBasedRLEnv,
    command_name: str,
    speed_gate: float = 2.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Heading alignment toward the gate, gated on closing speed.

    Pays ``cos(angle).clamp_min(0)`` ramped linearly from 0 at standstill to
    full at ``speed_gate`` m/s of closing speed — hovering aligned pays
    nothing (the farmable local optimum found in the 106B project).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name)
    target_pos = cmd.command[:, :3]

    drone_pos = asset.data.root_pos_w
    gate_dir = math_utils.normalize(target_pos - drone_pos)
    x_axis = torch.tensor([1.0, 0.0, 0.0], device=asset.device).expand(env.num_envs, 3)
    fwd = math_utils.normalize(math_utils.quat_apply(asset.data.root_quat_w, x_axis))
    alignment = (fwd * gate_dir).sum(dim=1).clamp(-1.0, 1.0).clamp_min(0.0)

    if speed_gate > 0.0:
        prev_distance = torch.norm(cmd.previous_pos - target_pos, dim=1)
        current_distance = torch.norm(drone_pos - target_pos, dim=1)
        closing_speed = (prev_distance - current_distance) / env.step_dt
        alignment = alignment * (closing_speed / speed_gate).clamp(0.0, 1.0)
    return alignment


def backtrack_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    behind_eps: float = 0.05,
    half_width: float = 0.75,
    half_height: float = 0.75,
) -> torch.Tensor:
    """1.0 while loitering in the back-side opening column of the previous gate.

    Punishes the overshoot → U-turn → re-cross pattern (106B
    reward_backtrack_penalty). Only active once at least one gate has been
    passed this episode.
    """
    cmd = env.command_manager.get_term(command_name)
    track = cmd.track
    env_ids = cmd.env_ids

    prev_idx = (cmd.next_gate_idx - 1) % cmd.num_gates
    prev_gate_pos = cmd._gate_center_w(track.data.object_link_pos_w[env_ids, prev_idx])
    prev_gate_quat = track.data.object_quat_w[env_ids, prev_idx]

    drone_pos = cmd.robot.data.root_pos_w
    rel = math_utils.quat_apply(math_utils.quat_inv(prev_gate_quat), drone_pos - prev_gate_pos)

    has_passed = cmd.gates_passed_count > 0
    behind = rel[:, 0] < -behind_eps
    in_column = (rel[:, 1].abs() < half_width) & (rel[:, 2].abs() < half_height)
    return (has_passed & behind & in_column).float()
