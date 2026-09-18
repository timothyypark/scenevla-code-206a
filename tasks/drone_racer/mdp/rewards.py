# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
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


def forward_speed(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Velocity component projected onto the vector toward the next gate.

    Rewards the drone for moving directly toward the next gate. Returns a
    scalar per environment equal to ``dot(velocity, unit_vec_to_gate)``.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Projected speed toward gate per environment (m/s). Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    target = env.command_manager.get_term(command_name).command[:, :3]
    vel = asset.data.root_lin_vel_w
    to_gate = torch.nn.functional.normalize(target - asset.data.root_pos_w, dim=1)
    return (vel * to_gate).sum(dim=1)


def min_height(
    env: ManagerBasedRLEnv,
    threshold: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward for staying above a minimum height.

    Returns ``max(0, z - threshold)`` per environment, encouraging the drone
    to remain above the given altitude.

    Args:
        env: The RL environment instance.
        threshold: Minimum height in metres below which no reward is given.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Height excess above threshold, clipped at 0. Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.clamp(asset.data.root_pos_w[:, 2] - threshold, min=0.0)


def gate_push_through(
    env: ManagerBasedRLEnv,
    command_name: str,
    near_threshold: float = 2.0,
    min_vel: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Constant reward when near a gate, on the approach side, moving through it.

    Breaks hover equilibrium without biasing the race line — any approach angle
    that produces enough normal-direction velocity earns the same flat reward
    per step.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        near_threshold: Distance (m) along gate normal within which the reward activates.
        min_vel: Minimum velocity (m/s) along gate normal required to earn reward.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Binary reward (0 or 1) per environment. Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name)

    next_gate = cmd.command  # (num_envs, 7): pos + quat
    _, _, yaw = math_utils.euler_xyz_from_quat(next_gate[:, 3:7])
    normal_xy = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=1)  # (num_envs, 2)

    rel_pos_xy = asset.data.root_pos_w[:, :2] - next_gate[:, :2]
    projection = (rel_pos_xy * normal_xy).sum(dim=1)  # signed distance along normal
    vel_normal = (asset.data.root_lin_vel_w[:, :2] * normal_xy).sum(dim=1)

    near = projection.abs() < near_threshold
    approach_side = projection < 0.0  # drone hasn't crossed yet
    pushing = vel_normal > min_vel

    return (near & approach_side & pushing).float()


def gate_approach_alignment(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward for aligning velocity with the gate normal on approach.

    Computes the dot product between the drone's normalised velocity and the
    gate's normal vector, rewarding approaches that are perpendicular to the
    gate plane.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Alignment reward in [-1, 1] per environment. Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name)

    gate_quat = cmd.command[:, 3:7]
    gate_normal = math_utils.quat_apply(
        gate_quat,
        torch.tensor([1.0, 0.0, 0.0], device=asset.device).expand(env.num_envs, 3),
    )
    vel = torch.nn.functional.normalize(asset.data.root_lin_vel_w, dim=1)
    return (vel * gate_normal).sum(dim=1)
