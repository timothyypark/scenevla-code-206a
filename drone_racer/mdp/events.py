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
from pathlib import Path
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

    asset: Articulation = env.scene[asset_cfg_name]
    body_id = asset.body_names.index(body_name)
    if env_ids is None:
        env_ids = torch.arange(asset.num_instances, device=asset.device)
    env_ids_cpu = env_ids.detach().cpu()
    n = env_ids_cpu.numel()

    lo, hi = float(scale_range[0]), float(scale_range[1])
    s = torch.empty(n).uniform_(lo, hi) if hi > lo else torch.full((n,), lo)

    # Homogeneous scaling from the five-inch base (matches DroneSpec.from_scale).
    from drone_racer.assets.drone_physics import _F5_IXX, _F5_IYY, _F5_IZZ, _F5_MASS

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


def apply_gate_overrides(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    overrides_path: str,
    asset_cfg_name: str = "track",
) -> None:
    """Move gates to poses written by the viser gate editor, if any.

    Lets a running job be re-aimed from the browser: the editor writes
    ``{gate_index: {pos, quat}}`` and this reads it at reset, so "move the gate
    and retry" is an experiment against the live policy rather than a preview.
    The file is re-read on modification only — a reset happens thousands of
    times a second across the batch and parsing JSON on each would cost more
    than the physics.

    Runs AFTER :func:`randomize_gate_poses` when both are configured, so an
    explicitly placed gate stays where it was put rather than being jittered
    off it. Poses are in the environment-local (map) frame, matching the track
    YAML and the pose bus.

    Args:
        env: The simulation environment.
        env_ids: Indices of environments to reset.
        overrides_path: JSON file the viewer writes.
        asset_cfg_name: Scene key for the gate collection.
    """
    import json
    import os

    path = overrides_path
    stamp = os.path.getmtime(path) if os.path.exists(path) else None
    cache = getattr(env, "_gate_override_cache", (None, {}))
    if cache[0] != stamp:
        loaded = json.loads(Path(path).read_text() or "{}") if stamp is not None else {}
        cache = (stamp, loaded)
        env._gate_override_cache = cache
        if loaded:
            print(f"[viser] gate overrides applied: {sorted(loaded)}", flush=True)
    overrides = cache[1]
    if not overrides:
        return

    track = env.scene[asset_cfg_name]
    state = track.data.object_link_pose_w[env_ids].clone()
    origins = env.scene.env_origins[env_ids].unsqueeze(1)
    for index, pose in overrides.items():
        state[:, int(index), :3] = (
            torch.tensor(pose["pos"], device=track.device) + origins[:, 0]
        )
        state[:, int(index), 3:7] = torch.tensor(pose["quat"], device=track.device)
    track.write_object_link_pose_to_sim(state, env_ids=env_ids)


def sample_procedural_track(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg_name: str = "track",
) -> None:
    """Rebuild the whole course, per environment, from the eleven laps' statistics.

    :func:`randomize_gate_poses` perturbs one reconstruction by its own error
    bars. This replaces it: at every reset each environment gets a course
    freshly sampled from the measured per-leg distribution (see
    :mod:`drone_racer.utils.procedural_track`), so the policy never sees the
    same track twice and the real course is a draw from the training
    distribution rather than the thing being memorised. The map disagreeing
    with its own demonstration rail by ~1 m then stops being a question worth
    answering.

    The scene still needs a gate collection to write into, so build it from
    ``tracks/q2_17gate_msam.yaml`` as before -- the YAML's gate count, asset and
    opening geometry are what this uses; only its positions are replaced, and
    they are replaced before the first physics step of every episode.

    Nothing else may assume the nominal map: the demonstration-rail RSI and the
    ``station22`` slab are both expressed in reconstruction coordinates and are
    meaningless on a sampled course. Gate-relative initialization
    (``gate_lineup_distance`` / the replay buffer) is what pairs with this.

    Args:
        env: The simulation environment.
        env_ids: Indices of environments to reset.
        asset_cfg_name: Scene key for the gate collection.
    """
    from ..utils.procedural_track import Q2_LEG_STATS, sample_tracks

    track = env.scene[asset_cfg_name]
    assert track.num_objects == Q2_LEG_STATS.num_gates, (
        f"scene has {track.num_objects} gates, statistics describe {Q2_LEG_STATS.num_gates}"
    )
    positions, orientations = sample_tracks(Q2_LEG_STATS, len(env_ids), track.device)
    positions = positions + env.scene.env_origins[env_ids].unsqueeze(1)
    track.write_object_link_pose_to_sim(
        torch.cat([positions, orientations], dim=-1), env_ids=env_ids
    )


def randomize_gate_poses(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pos_range: dict[str, tuple[float, float]] | None = None,
    yaw_range: tuple[float, float] = (0.0, 0.0),
    scale_range: tuple[float, float] = (1.0, 1.0),
    asset_cfg_name: str = "track",
) -> None:
    """Give every environment its own copy of the track, perturbed at reset.

    The map we train on is a reconstruction, and its error is not one number:
    the 11-lap MegaSaM amalgamation resolves SHAPE and SCALE to very different
    precision, and the two behave differently.

    * **Shape** — where each gate sits relative to its neighbours. Cross-run
      agreement is 1.5 m mean / 3.7 m worst, and the disagreements are roughly
      independent gate to gate. That is ``pos_range``: an independent draw per
      gate per environment.
    * **Scale** — one number stretching the whole course about the launch pad.
      Our two metric anchors (the 2.7 m gate through PnP, and IMU gravity)
      agree to ~2% with each other and disagree with the cakeflight map by
      ~18%. Scale error is perfectly correlated across gates and grows with
      distance from the pad, so independent jitter cannot represent it — it
      gets its own scalar per environment, ``scale_range``.
    * **Yaw** — MegaSaM gives gate positions, not gate orientations; the yaws
      in the track YAML are inferred from the direction the pilot flew through
      each gate. ``yaw_range`` covers that inference.

    Randomizing here is not only robustness insurance. The policy reads gate
    poses out of the physics state (see
    :meth:`~drone_racer.mdp.commands.GateTargetingCommand._update_command`), so
    it always observes where the gate ACTUALLY is — moving gates does not make
    the task ambiguous, it makes a memorized trajectory worthless and forces a
    gate-relative flying policy. That is the behaviour that survives the real
    course differing from our reconstruction.

    Args:
        env: The simulation environment.
        env_ids: Indices of environments to reset.
        pos_range: Per-axis uniform bounds (m) on each gate's independent
            position offset. Keys: ``x, y, z``; missing axes do not move.
        yaw_range: Uniform bounds (rad) on each gate's yaw offset about world
            +z.
        scale_range: Uniform bounds on the course-wide scale factor. Applied
            about the environment origin, which every Q2 map places at the
            launch pad (``robot_init_pos`` is ``[0, 0, z]``).
        asset_cfg_name: Scene key for the gate collection.
    """
    from ..utils.gate_perturbation import perturb_gate_poses

    track = env.scene[asset_cfg_name]
    device = track.device

    # default_object_state is stored in the env-LOCAL frame, so the pad sits at
    # its origin and a plain multiply is a stretch about the pad.
    default = track.data.default_object_state[env_ids, :, :7]
    positions, orientations, scale = perturb_gate_poses(
        default[..., :3],
        default[..., 3:7],
        pos_bounds=tuple(
            (pos_range or {}).get(key, (0.0, 0.0)) for key in ("x", "y", "z")
        ),
        yaw_bounds=yaw_range,
        scale_bounds=scale_range,
    )

    positions = positions + env.scene.env_origins[env_ids].unsqueeze(1)
    track.write_object_link_pose_to_sim(
        torch.cat([positions, orientations], dim=-1), env_ids=env_ids
    )

    # The RSI demonstration rail is expressed in NOMINAL map coordinates, so a
    # stretched course would spawn the drone off its own racing line — by 7.5 m
    # at the last gate for a 5% stretch. Publish the factor; the command term's
    # rail reset stretches spawn positions to match (velocities are left alone:
    # a longer course does not make the drone faster).
    if not hasattr(env, "gate_scale"):
        env.gate_scale = torch.ones(env.num_envs, device=device)
    env.gate_scale[env_ids] = scale


def sample_gate_drill(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    range_m: tuple[float, float] = (4.0, 14.0),
    bearing_rad: tuple[float, float] = (-0.7, 0.7),
    height_m: tuple[float, float] = (0.0, 5.7),
    gate_yaw_jitter_rad: tuple[float, float] = (-0.5, 0.5),
    leg_m: tuple[float, float] = (6.0, 20.0),
    turn_rad: tuple[float, float] = (-1.2, 1.2),
    climb_m: tuple[float, float] = (-1.5, 4.0),
    min_bottom_m: float = 0.0,
    asset_cfg_name: str = "track",
) -> None:
    """Put ONE gate somewhere in front of the drone, and one more beyond it.

    The 17-gate task asks a policy to fly a course before it can fly a gate.
    This is the drill underneath it: every episode is a gate at a fresh range,
    bearing, height and yaw, with a second gate past it so the observation's
    look-ahead half means what it means in the race. Pass both and the episode
    is over — a few seconds, two gate events, and no course to memorise.

    Why a second gate rather than one: the policy's observation is the target
    gate's four image corners AND the next gate's, and the next-gate half is
    what it flies the turns on. A single-gate drill would train that half to
    read a duplicate of the target, which is a state the race never contains.
    Why not more than two: the point of the drill is the gate, and a third gate
    only adds course.

    The gate is always in front (``bearing_rad`` well inside +-90 deg) because
    the drill is threading a gate, not searching for one; the spawn scheme lines
    the drone up on it and the reward is the same team1 reward the race uses, so
    a policy trained here is not learning a different task, only a shorter one.

    Args:
        env: The simulation environment.
        env_ids: Indices of environments to reset.
        range_m: Uniform bounds on the pad-to-first-gate distance (m).
        bearing_rad: Uniform bounds on the first gate's bearing off the pad's
            heading, which the drill takes to be world +x.
        height_m: Uniform bounds on the first gate's height (m). Like everything
            written to the gate collection this is the PRIM pose, and
            ``grand_prix_gate.usda`` anchors its prim at the frame bottom with
            the flyable opening 1.36 m above it — so 0.0 is a gate resting on
            the ground whose opening centre is at 1.36 m, not a gate centred on
            the floor. The default range spans the official course exactly:
            gate 6's frame sits on the ground and gate 8's opening centre is
            7.05 m up.
        gate_yaw_jitter_rad: Uniform bounds on how far the first gate's facing
            departs from the line the drone approaches it along. Zero would
            mean every gate is presented square-on, which is the one approach
            the race never gives.
        leg_m: Uniform bounds on the first-to-second gate leg length (m).
        turn_rad: Uniform bounds on the heading change into the second gate.
        climb_m: Uniform bounds on the second gate's climb over the first (m).
        min_bottom_m: Floor on both gates' frame bottoms, applied after
            sampling, so no gate is ever partly buried. The second gate's climb
            is sampled independently of the first gate's height, so it is the
            one that would otherwise end up underground.
        asset_cfg_name: Scene key for the gate collection.
    """
    track = env.scene[asset_cfg_name]
    device = track.device
    n = len(env_ids)
    assert track.num_objects == 2, (
        f"the gate drill needs a 2-gate scene, got {track.num_objects}"
    )

    def _u(bounds: tuple[float, float]) -> torch.Tensor:
        return torch.empty(n, device=device).uniform_(*bounds)

    bearing = _u(bearing_rad)
    radius = _u(range_m)
    first = torch.stack(
        [radius * bearing.cos(), radius * bearing.sin(), _u(height_m)], dim=-1
    )

    # The second gate continues from the first along a turned leg. Heading is
    # measured in the horizontal plane, so the climb is added on top of a leg
    # whose horizontal extent is the full sampled length -- the drill does not
    # need the grade envelope the course sampler enforces.
    heading = bearing + _u(turn_rad)
    leg = _u(leg_m)
    second = first + torch.stack(
        [leg * heading.cos(), leg * heading.sin(), _u(climb_m)], dim=-1
    )
    first[:, 2] = first[:, 2].clamp_min(min_bottom_m)
    second[:, 2] = second[:, 2].clamp_min(min_bottom_m)

    # Gate 1 faces the bisector of the way in and the way out, as a real gate on
    # a course does; gate 2 has no outgoing leg and faces along its approach.
    approach = torch.atan2(first[:, 1], first[:, 0])
    first_yaw = 0.5 * torch.atan2(
        approach.sin() + heading.sin(), approach.cos() + heading.cos()
    ) + _u(gate_yaw_jitter_rad)
    yaw = torch.stack([first_yaw, heading], dim=1)

    positions = torch.stack([first, second], dim=1) + env.scene.env_origins[
        env_ids
    ].unsqueeze(1)
    half = 0.5 * yaw
    zero = torch.zeros_like(half)
    orientations = torch.stack([half.cos(), zero, zero, half.sin()], dim=-1)
    track.write_object_link_pose_to_sim(
        torch.cat([positions, orientations], dim=-1), env_ids=env_ids
    )


def randomize_dome_light_texture(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    light_prim_path: str,
    texture_files: list[str],
) -> None:
    """Change the shared dome texture once when environment zero resets."""
    if 0 not in env_ids:
        return
    import omni.usd
    from pxr import UsdLux

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(light_prim_path)
    assert prim.IsValid(), light_prim_path
    attr = UsdLux.DomeLight(prim).GetTextureFileAttr()
    assert attr.IsValid() and texture_files
    attr.Set(random.choice(texture_files))
