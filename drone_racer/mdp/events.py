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

    range_list = [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)

    gate_pos = gate_pose[env_ids, :3]
    gate_quat = gate_pose[env_ids, 3:7]
    if isinstance(forward_offset, torch.Tensor):
        offset_x = forward_offset[env_ids] if forward_offset.shape[0] != len(env_ids) else forward_offset
    else:
        offset_x = torch.full((len(env_ids),), float(forward_offset), device=asset.device)
    offset = torch.zeros(len(env_ids), 3, device=asset.device)
    offset[:, 0] = offset_x
    offset_world = math_utils.quat_apply(gate_quat, offset)
    pos_after_prev_gate = gate_pos + offset_world

    # gate_pose comes from the track's world-frame COM poses, which already
    # include the env origin — do NOT add default_root_state / env_origins on
    # top (that offset every spawn by robot_init_pos, +28.4 m on the Q1 map).
    positions = pos_after_prev_gate + rand_samples[:, 0:3]
    orientations_delta = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
    # Face along the gate's forward axis (the track direction), jittered.
    orientations = math_utils.quat_mul(gate_quat, orientations_delta)

    range_list = [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)

    velocities = root_states[:, 7:13] + rand_samples

    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)


def set_drone_body_physics(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    spec_name: str = "seven_in",
    body_name: str = "body",
    asset_cfg_name: str = "robot",
) -> None:
    """Force the spawned drone's physics mass/inertia to match a :class:`DroneSpec`.

    The seven-inch USD ships the un-rescaled 0.5 kg five-inch body with
    ``diagonalInertia=(0,0,0)`` (PhysX then auto-computes a ~5x-too-small
    inertia). The CTBR controller assumes the scaled 1.524 kg / (0.0192,0.0192,
    0.0385) plant, so the drone flew ~1.8x too light and ~5x too twitchy and
    learned to hover. This event writes the correct total mass (put on the body
    link so ``sum == spec.mass``) and body diagonal inertia via the physics
    view, and syncs IsaacLab's cached ``default_mass``/``default_inertia`` so
    downstream reads and mass-scale DR start from the right baseline.

    Wire as ``EventTerm(mode="startup")`` for a fixed plant; per-env physics
    randomization is layered on top by :func:`randomize_drone_body_physics`.
    """
    from drone_racer.assets.drone_physics import DRONE_SPECS

    spec = DRONE_SPECS[spec_name]
    asset: Articulation = env.scene[asset_cfg_name]
    body_id = asset.body_names.index(body_name)

    # Startup events pass env_ids=None (all envs).
    if env_ids is None:
        env_ids = torch.arange(asset.num_instances, device=asset.device)

    # physx view tensors live on CPU; index them with CPU env ids.
    view = asset.root_physx_view
    env_ids_cpu = env_ids.detach().cpu()
    masses = view.get_masses().clone()
    inertias = view.get_inertias().clone()

    # Put the remaining (target - propeller) mass on the body link so the
    # all-up mass equals spec.mass exactly.
    prop_mass = masses.sum(dim=1) - masses[:, body_id]
    masses[env_ids_cpu, body_id] = float(spec.mass) - prop_mass[env_ids_cpu]

    # Body diagonal inertia (row-major 3x3 -> flat indices 0,4,8); zero the
    # off-diagonal terms for a principal-axis body frame.
    inertias[env_ids_cpu, body_id, 0] = float(spec.ixx)
    inertias[env_ids_cpu, body_id, 4] = float(spec.iyy)
    inertias[env_ids_cpu, body_id, 8] = float(spec.izz)
    for k in (1, 2, 3, 5, 6, 7):
        inertias[env_ids_cpu, body_id, k] = 0.0

    view.set_masses(masses, env_ids_cpu)
    view.set_inertias(inertias, env_ids_cpu)

    # Keep IsaacLab's cached defaults consistent (used by reward/obs and by
    # mass-scale DR as its multiplicative baseline).
    dev = asset.data.default_mass.device
    asset.data.default_mass[env_ids] = masses[env_ids_cpu].to(dev)
    if hasattr(asset.data, "default_inertia"):
        asset.data.default_inertia[env_ids] = inertias[env_ids_cpu].to(dev)


def randomize_drone_body_physics(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    scale_range: tuple[float, float] = (1.45, 1.45),
    body_name: str = "body",
    asset_cfg_name: str = "robot",
) -> None:
    """Per-env physics-plant randomization across the drone-size family.

    Samples a linear size scale ``s ~ U(scale_range)`` per environment and
    writes the corresponding homogeneous-scaling mass (``m0*s^3``) and body
    diagonal inertia (``I0*s^5``) to the physics view — the runtime "warp
    override" that lets one policy generalize across 5"/7"/9"-class plants
    (s=1.0 / 1.45 / 1.86). ``scale_range=(1.45, 1.45)`` reproduces the fixed
    seven-inch plant; the procedural curriculum widens the range over time
    ("freeze then randomize"). Wire as ``EventTerm(mode="reset")``.

    Note: the CTBR controller keeps its fixed nominal assumptions, so a wider
    range is a genuine robustness challenge — pair with Layer-A CTBR DR and a
    curriculum that opens the range gradually.
    """
    from drone_racer.assets.drone_physics import interpolate_spec

    asset: Articulation = env.scene[asset_cfg_name]
    body_id = asset.body_names.index(body_name)
    if env_ids is None:
        env_ids = torch.arange(asset.num_instances, device=asset.device)
    env_ids_cpu = env_ids.detach().cpu()
    n = env_ids_cpu.numel()

    lo, hi = float(scale_range[0]), float(scale_range[1])
    s = torch.empty(n).uniform_(lo, hi) if hi > lo else torch.full((n,), lo)

    # Homogeneous scaling from the five-inch base (matches DroneSpec.from_scale).
    from drone_racer.assets.drone_physics import _F5_MASS, _F5_IXX, _F5_IYY, _F5_IZZ

    target_mass = _F5_MASS * s**3
    ixx = _F5_IXX * s**5
    iyy = _F5_IYY * s**5
    izz = _F5_IZZ * s**5

    masses = asset.root_physx_view.get_masses().clone()
    inertias = asset.root_physx_view.get_inertias().clone()

    prop_mass = masses.sum(dim=1) - masses[:, body_id]
    masses[env_ids_cpu, body_id] = target_mass - prop_mass[env_ids_cpu]
    inertias[env_ids_cpu, body_id, 0] = ixx
    inertias[env_ids_cpu, body_id, 4] = iyy
    inertias[env_ids_cpu, body_id, 8] = izz
    for k in (1, 2, 3, 5, 6, 7):
        inertias[env_ids_cpu, body_id, k] = 0.0

    asset.root_physx_view.set_masses(masses, env_ids_cpu)
    asset.root_physx_view.set_inertias(inertias, env_ids_cpu)


def randomize_ctbr_dynamics(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    action_name: str = "control_action",
) -> None:
    """Resample the CTBR action term's domain-randomization parameters.

    Ported from the 106B DroneRaceQ1 per-episode randomization: drag
    coefficient, thrust authority, inertia(-equivalent torque) scale, rotor
    lag, airspeed-thrust convergence, rate-loop gain scale, and action
    latency. Wire as an ``EventTerm(mode="reset")`` in envs that use
    :class:`~drone_racer.mdp.ctbr_actions.RateControlAction`.
    """
    term = env.action_manager.get_term(action_name)
    if not hasattr(term, "resample_randomization"):
        raise TypeError(
            f"Action term '{action_name}' ({type(term).__name__}) does not support "
            "CTBR domain randomization; use RateControlAction."
        )
    term.resample_randomization(env_ids)
