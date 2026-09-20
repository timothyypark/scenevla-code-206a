# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""MDP event handlers for drone racing environment resets.

Provides functions to reset the drone pose and velocity relative to gate
positions after episode terminations or resampling events.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation, RigidObject

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def reset_after_prev_gate(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    gate_pose: torch.Tensor,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg_name: str = "robot",
    forward_offset: float | torch.Tensor = 1.0,
) -> None:
    """Reset the drone to a randomised pose behind the previously cleared gate.

    Places the asset 1 m ahead of the gate (along its forward axis) with
    uniformly sampled position and orientation offsets, then sets a random
    initial velocity drawn from the provided ranges.

    Args:
        env: The simulation environment.
        env_ids: Indices of environments to reset.
        gate_pose: World-frame pose of the reference gate.
            Shape: ``(num_envs, 7)`` as ``[x, y, z, qw, qx, qy, qz]``.
        pose_range: Per-axis uniform sampling bounds for position (m) and
            orientation (rad) offsets. Keys: ``x, y, z, roll, pitch, yaw``.
        velocity_range: Per-axis uniform sampling bounds for linear (m/s) and
            angular (rad/s) velocities. Keys: ``x, y, z, roll, pitch, yaw``.
        asset_cfg_name: Scene key for the robot asset.
    """
    asset: RigidObject | Articulation = env.scene[asset_cfg_name]
    root_states = asset.data.default_root_state[env_ids].clone()

    range_list = [
        pose_range.get(key, (0.0, 0.0))
        for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(
        ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device
    )

    gate_pos = gate_pose[env_ids, :3]
    gate_quat = gate_pose[env_ids, 3:7]
    if isinstance(forward_offset, torch.Tensor):
        offset_x = (
            forward_offset[env_ids]
            if forward_offset.shape[0] != len(env_ids)
            else forward_offset
        )
    else:
        offset_x = torch.full(
            (len(env_ids),), float(forward_offset), device=asset.device
        )
    offset = torch.zeros(len(env_ids), 3, device=asset.device)
    offset[:, 0] = offset_x
    offset_world = math_utils.quat_apply(gate_quat, offset)
    pos_after_prev_gate = gate_pos + offset_world

    # gate_pose comes from the track's world-frame COM poses, which already
    # include the env origin — do NOT add default_root_state / env_origins on
    # top (that offset every spawn by robot_init_pos, +28.4 m on the Q1 map).
    positions = pos_after_prev_gate + rand_samples[:, 0:3]
    orientations_delta = math_utils.quat_from_euler_xyz(
        rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
    )
    # Face along the gate's forward axis (the track direction), jittered.
    orientations = math_utils.quat_mul(gate_quat, orientations_delta)

    range_list = [
        velocity_range.get(key, (0.0, 0.0))
        for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(
        ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device
    )

    velocities = root_states[:, 7:13] + rand_samples

    asset.write_root_pose_to_sim(
        torch.cat([positions, orientations], dim=-1), env_ids=env_ids
    )
    asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)
