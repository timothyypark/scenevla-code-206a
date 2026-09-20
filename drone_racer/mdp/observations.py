# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""MDP observation functions for drone racing.

Provides observation terms that extract drone state information in various
reference frames (world, body, gate-relative) for the RL policy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import math

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

from drone_racer.utils.gate_keypoint_projector import (
    body_camera_rotation,
    pinhole_project,
    pinhole_project_norm,
)
from drone_racer.utils.logger import log

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def root_lin_vel_b(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root linear velocity in the body frame.

    Args:
        env: The RL environment instance.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Linear velocity ``[vx, vy, vz]`` in body frame. Shape: ``(num_envs, 3)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    lin_vel = asset.data.root_lin_vel_b.reshape(env.num_envs, 3)
    log(env, ["vx", "vy", "vz"], lin_vel)
    return lin_vel


def root_ang_vel_b(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root angular velocity in the body frame.

    Args:
        env: The RL environment instance.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Angular velocity ``[wx, wy, wz]`` in body frame. Shape: ``(num_envs, 3)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    ang_vel = asset.data.root_ang_vel_b.reshape(env.num_envs, 3)
    log(env, ["wx", "wy", "wz"], ang_vel)
    return ang_vel


def root_quat_w(
    env: ManagerBasedRLEnv, make_quat_unique: bool = False, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Root orientation quaternion in the world frame.

    Args:
        env: The RL environment instance.
        make_quat_unique: If True, ensures the quaternion has a non-negative
            real part (w >= 0) to remove the double-cover ambiguity.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Quaternion ``[w, x, y, z]`` in world frame. Shape: ``(num_envs, 4)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w
    log(env, ["qw", "qx", "qy", "qz"], quat)
    return math_utils.quat_unique(quat) if make_quat_unique else quat


def root_rotmat_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root orientation as a flattened 3x3 rotation matrix in the world frame.

    Args:
        env: The RL environment instance.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Row-major flattened rotation matrix. Shape: ``(num_envs, 9)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w
    rotmat = math_utils.matrix_from_quat(quat)
    flat_rotmat = rotmat.view(-1, 9)
    log(env, ["r11", "r12", "r13", "r21", "r22", "r23", "r31", "r32", "r33"], flat_rotmat)
    return flat_rotmat


def root_pos_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root position in the world frame.

    Args:
        env: The RL environment instance.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Position ``[x, y, z]`` in world frame. Shape: ``(num_envs, 3)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    position = asset.data.root_pos_w
    log(env, ["px", "py", "pz"], position)
    return position


def root_pos_g(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root position in the MAP frame — the deployment's global position feedback.

    World position minus the environment origin, which every Q2 map anchors at
    the launch pad. That is the same quantity the deployment pilot publishes as
    ``est.p``: a map-frame position from the vision/map anchor, not a world
    coordinate the drone could never know. Using it here rather than
    :func:`root_pos_w` is what lets a policy trained in sim read its live
    counterpart at deploy time without a frame conversion.

    Args:
        env: The RL environment instance.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Position ``[x, y, z]`` in the map frame. Shape: ``(num_envs, 3)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_pos_w - env.scene.env_origins


def root_pose_g(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Drone pose expressed in the current target gate's reference frame.

    Transforms the drone's world-frame pose into the gate-local coordinate
    system by inverting the gate quaternion and rotating/translating accordingly.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Pose ``[x, y, z, qw, qx, qy, qz]`` in gate frame.
        Shape: ``(num_envs, 7)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]

    gate_pose_w = env.command_manager.get_term(command_name).command
    drone_pose_w = asset.data.root_state_w[:, :7]

    gate_pos_w = gate_pose_w[:, :3]
    gate_quat_w = gate_pose_w[:, 3:7]
    drone_pos_w = drone_pose_w[:, :3]
    drone_quat_w = drone_pose_w[:, 3:7]

    gate_quat_w_inv = math_utils.quat_inv(gate_quat_w)
    rel_pos = drone_pos_w - gate_pos_w
    drone_pos_g = math_utils.quat_apply(gate_quat_w_inv, rel_pos)
    drone_quat_g = math_utils.quat_mul(gate_quat_w_inv, drone_quat_w)

    return torch.cat([drone_pos_g, drone_quat_g], dim=-1)


def next_gate_pose_g(
    env: ManagerBasedRLEnv,
    command_name: str,
) -> torch.Tensor:
    """Next gate pose expressed in the current target gate's reference frame.

    Useful for providing the policy with look-ahead information about
    the upcoming gate relative to the one it is currently approaching.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing gate poses.

    Returns:
        Pose ``[x, y, z, qw, qx, qy, qz]`` of the next gate in the
        current gate's frame. Shape: ``(num_envs, 7)``.
    """
    cmd_term = env.command_manager.get_term(command_name)
    gate_pose_w = cmd_term.command
    next_gate_pose_w = cmd_term.next_gate

    gate_pos_w = gate_pose_w[:, :3]
    gate_quat_w = gate_pose_w[:, 3:7]
    next_gate_pos_w = next_gate_pose_w[:, :3]
    next_gate_quat_w = next_gate_pose_w[:, 3:7]

    gate_quat_w_inv = math_utils.quat_inv(gate_quat_w)
    rel_pos = next_gate_pos_w - gate_pos_w
    next_gate_pos_g = math_utils.quat_apply(gate_quat_w_inv, rel_pos)
    next_gate_quat_g = math_utils.quat_mul(gate_quat_w_inv, next_gate_quat_w)

    return torch.cat([next_gate_pos_g, next_gate_quat_g], dim=-1)


def next_gate_pos_g(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Position of the upcoming gate (one after current target) in the current gate's frame.

    Provides single-step look-ahead so the policy can anticipate the next turn.
    The position vector is expressed in the current target gate's local
    coordinate system, inspired by EECS106B's observation design.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing gate poses.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Position ``[x, y, z]`` of the upcoming gate relative to the current
        target gate, in the current gate's local frame. Shape: ``(num_envs, 3)``.
    """
    cmd_term = env.command_manager.get_term(command_name)
    gate_pose_w = cmd_term.command
    next_gate_pose_w = cmd_term.next_gate

    gate_pos_w = gate_pose_w[:, :3]
    gate_quat_w = gate_pose_w[:, 3:7]
    next_gate_pos_w = next_gate_pose_w[:, :3]

    gate_quat_w_inv = math_utils.quat_inv(gate_quat_w)
    rel_pos = next_gate_pos_w - gate_pos_w
    return math_utils.quat_apply(gate_quat_w_inv, rel_pos)


def target_pos_b(
    env: ManagerBasedRLEnv,
    command_name: str | None = None,
    target_pos: list | None = None,
    z_trim: float | list[float] = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Target position expressed in the drone's body frame.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
            Required when ``target_pos`` is ``None``.
        target_pos: Optional fixed target ``[x, y, z]`` in local env frame.
            When provided, overrides the command-based target.
        z_trim: Vertical aim-trim (m) added to the observed target — the sim
            counterpart of policy_pilot's per-gate ``aim_trim``. Scalar applies
            to all gates; a list gives one trim per gate index (deployment used
            exactly this to compensate the policy's slope-proportional glide
            undershoot, which otherwise clips the opening's bottom bar on
            steep descending legs).
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Position vector to target in body frame. Shape: ``(num_envs, 3)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]

    if target_pos is None:
        cmd = env.command_manager.get_term(command_name)
        target_pos_tensor = cmd.command[:, :3]
        if isinstance(z_trim, (list, tuple)):
            trims = torch.tensor(z_trim, dtype=torch.float32, device=asset.device)
            idx = cmd.next_gate_idx.long().clamp(max=len(z_trim) - 1)
            target_pos_tensor = target_pos_tensor.clone()
            target_pos_tensor[:, 2] += trims[idx]
        elif z_trim != 0.0:
            target_pos_tensor = target_pos_tensor.clone()
            target_pos_tensor[:, 2] += z_trim
    else:
        target_pos_tensor = (
            torch.tensor(target_pos, dtype=torch.float32, device=asset.device).repeat(env.num_envs, 1)
            + env.scene.env_origins
        )

    pos_b, _ = math_utils.subtract_frame_transforms(asset.data.root_pos_w, asset.data.root_quat_w, target_pos_tensor)

    return pos_b


def uprightness(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Scalar uprightness metric: z-component of the drone's body-frame up-vector.

    Returns 1.0 when perfectly upright, 0.0 when horizontal, -1.0 when inverted.
    Useful as a stat for crash detection / reward shaping (inspired by EECS106B).

    Args:
        env: The RL environment instance.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Uprightness scalar per environment. Shape: ``(num_envs, 1)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w
    rotmat = math_utils.matrix_from_quat(quat)
    up_z = rotmat[:, 2, 2]
    return up_z.unsqueeze(-1)


# ---------------------------------------------------------------------------
# Gate observations
# ---------------------------------------------------------------------------

def points_to_body_frame(
    env: ManagerBasedRLEnv,
    points_w: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Express a batch of world-frame points in the drone's body frame.

    Args:
        env: The RL environment instance.
        points_w: World-frame points. Shape: ``(num_envs, num_points, 3)``.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Flattened body-frame points. Shape: ``(num_envs, num_points * 3)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    n, k = points_w.shape[0], points_w.shape[1]
    quat_inv = math_utils.quat_inv(asset.data.root_quat_w)
    rel_pos = points_w - asset.data.root_pos_w.unsqueeze(1)
    return math_utils.quat_apply(
        quat_inv.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4),
        rel_pos.reshape(-1, 3),
    ).reshape(n, k * 3)


def gate_corners_image(
    env: ManagerBasedRLEnv,
    command_name: str,
    gate_attr: str,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    tilt_deg: float,
    bearing_mrad: tuple[float, float],
    range_frac: tuple[float, float],
    far_range_m: float,
    corner_jitter_px: float = 0.0,
    corner_dropout: float = 0.0,
    detection_dropout: float = 0.0,
    corner_swap: float = 0.0,
    ego_noise_m: float = 0.0,
    ego_noise_tau_s: float = 1.0,
    ego_noise_key: str = "",
    association_probability: tuple[tuple[float, ...], ...] = (),
    association_edge_bins_px: tuple[float, ...] = (),
    detector_rate_hz: float = 30.0,
    detection_hold_s: float = 0.1,
    output_scale: float = 1.0,
    coordinate_limit: float = 1.0,
    angular_fallback_blend: float = 0.0,
) -> torch.Tensor:
    """A gate's opening as the gate detector reports it: four image corners.

    This is the primitive the deployed perception stack actually produces, and
    the reason it is the observation is measured. Over 10,253 in-race frames of
    eleven complete laps (``data/q2data3``) the detector's ``corners`` are
    present in **99.4%** of frames — 14 blind gaps in eleven laps, the longest
    0.13 s — while the metric ``pnp`` range is present in only **60.9%**, and
    the law governing the dropout is apparent size, not time:
    ``P(pnp | quad clipped by the image border) = 0.000`` (n=2990) against
    0.868 unclipped. Range dies exactly when the gate is CLOSE. So metric
    body-frame corners are an input the drone cannot have on final approach,
    and image corners are one it essentially always has. Nothing is lost:
    apparent size encodes range (max side x range = 880 px*m for the 2.70 m
    outer frame), the network can read it, and it degrades the way the sensor
    does instead of vanishing.

    The projection is analytic through a virtual pinhole at the drone root
    (:func:`~drone_racer.utils.gate_keypoint_projector.body_camera_rotation`
    plus ``pinhole_project_norm``; intrinsics from ``assets.cameras``) — no renderer, so it runs batched and
    headless. Corners outside the frame are NOT dropped: their ``(u, v)`` is
    clamped to the border, which is what the real detector reports when it
    clips the quad, and only their visibility flag goes to zero.

    Two noise channels, both taken from the same eleven laps and both scaled by
    the range to the gate (below/above ``far_range_m``):

    * **bearing** — 1-2 mrad under 20 m, 20-45 mrad beyond. Applied as one
      small rotation of the whole quad about the camera's elevation and
      azimuth axes, because a bearing error moves every corner together.
    * **range / apparent size** — 0.8-1.6% under 20 m, 6-9% beyond. Applied as
      a scale of the quad about its own centre, which is exactly how a range
      error shows up in an image: the gate looks nearer or farther, but not
      elsewhere.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the gate poses.
        gate_attr: Which square to project — the command term attribute holding
            world-frame corners, ``"target_gate_inner_corners_w"`` or
            ``"next_gate_inner_corners_w"``.
        fx: Focal length in pixels (horizontal).
        fy: Focal length in pixels (vertical).
        cx: Principal point in pixels (horizontal).
        cy: Principal point in pixels (vertical).
        width: Image width in pixels.
        height: Image height in pixels.
        tilt_deg: Camera up-tilt from the body x-axis, in degrees.
        bearing_mrad: Bearing noise sigma in milliradians, ``(near, far)``.
        range_frac: Apparent-size noise sigma as a fraction, ``(near, far)``.
        far_range_m: Range splitting ``near`` from ``far``, in metres.

    Returns:
        Tensor of shape ``(num_envs, 12)`` — ``[u0, v0, vis0, ..., u3, v3,
        vis3]`` with ``u, v`` normalised to ``[0, 1]`` and ``vis`` in
        ``{0.0, 1.0}``.
    """
    n = env.num_envs
    corners_w = getattr(env.command_manager.get_term(command_name), gate_attr)
    clean_corners_b = points_to_body_frame(env, corners_w).reshape(n, 4, 3)

    # --- localization error, for a gate that is PLACED rather than seen ------
    #
    # At deploy the look-ahead gate is not detected. It is projected from the
    # known map through an estimated ego pose, so its error is a POSITION error
    # — one offset that moves all four corners together — and not the
    # independent per-corner jitter a detector produces. Modelling it as pixel
    # noise would train the policy against the wrong thing entirely: coherent
    # displacement is recoverable by a policy that tracks a gate over time,
    # incoherent jitter is not, and vice versa.
    #
    # Measured on recorded frames (q2vision.measure_yolo_localization), scoring
    # YOLO26n + PnP + the official map against gates the drone provably flew
    # through: 1.46 m median with a fix inside 4 m, degrading to 8-21 m as the
    # fix range grows, and ~8 m mid-leg where the chain is coasting. The error
    # is strongly correlated in time — it is an accumulated drift that resets
    # at every gate credit — so it is an Ornstein-Uhlenbeck process here, not
    # white noise resampled each step.
    map_corners_b = clean_corners_b
    if ego_noise_m > 0.0:
        key = ego_noise_key or gate_attr
        error = _gate_map_position_error(
            env,
            key,
            n,
            ego_noise_m,
            ego_noise_tau_s,
            clean_corners_b.device,
            clean_corners_b.dtype,
        )
        map_corners_b = clean_corners_b + error.unsqueeze(1)
    detector_corners_b = (
        clean_corners_b if association_probability else map_corners_b
    )
    R_bc = body_camera_rotation(tilt_deg).to(
        device=clean_corners_b.device, dtype=clean_corners_b.dtype
    )
    p_cam = detector_corners_b @ R_bc

    centre = p_cam.mean(dim=1, keepdim=True)  # (N, 1, 3)
    far = (centre.norm(dim=-1, keepdim=True) > far_range_m).to(p_cam.dtype)
    size_sigma = range_frac[0] + far * (range_frac[1] - range_frac[0])
    bearing_sigma = 1e-3 * (bearing_mrad[0] + far * (bearing_mrad[1] - bearing_mrad[0]))
    p_cam = centre + (p_cam - centre) * (1.0 + size_sigma * torch.randn_like(size_sigma))
    # Small rotation about the camera x (elevation) and y (azimuth) axes, to
    # first order p + w x p; the z component stays zero because roll about the
    # boresight is not a bearing error.
    axis = torch.zeros_like(centre)
    axis[..., :2] = bearing_sigma * torch.randn_like(centre[..., :2])
    p_cam = p_cam + torch.linalg.cross(axis.expand_as(p_cam), p_cam, dim=-1)

    uv = pinhole_project_norm(
        p_cam,
        fx,
        fy,
        cx,
        cy,
        width,
        height,
        coordinate_limit,
        angular_fallback_blend,
    ).reshape(n, 4, 3)

    # ---- what an INACCURATE detector does, which the two channels above do not
    #
    # Everything above moves the quad rigidly: one bearing rotation, one scale.
    # That is the error of a perfect detector looking through an imperfect
    # camera. The perception model in the deployment loop is not perfect, and
    # its errors are per-corner: each corner is regressed or matched
    # separately, so they jitter independently, individual corners drop out,
    # the whole detection is occasionally missed, and the corner ORDER is
    # sometimes permuted (measured in 3-30% of frames of the eleven laps).
    #
    # A policy trained only against rigid quad error learns to trust the
    # quad's SHAPE, which is exactly the thing an inaccurate detector gets
    # wrong. These channels are off by default and scale with the DR ladder.
    if corner_jitter_px > 0.0:
        px = torch.tensor([1.0 / max(width, 1), 1.0 / max(height, 1)], device=uv.device, dtype=uv.dtype)
        uv[..., :2] = uv[..., :2] + corner_jitter_px * px * torch.randn_like(uv[..., :2])
        uv[..., :2] = uv[..., :2].clamp(0.0, 1.0)
    if corner_swap > 0.0:
        # Swap an adjacent pair of corners: the detector matched them to the
        # wrong physical corner, so the quad it reports is self-crossed.
        hit = torch.rand(n, device=uv.device) < corner_swap
        if bool(hit.any()):
            i = torch.randint(0, 4, (n,), device=uv.device)
            j = (i + 1) % 4
            rows = torch.arange(n, device=uv.device)
            ui, uj = uv[rows, i].clone(), uv[rows, j].clone()
            uv[rows, i] = torch.where(hit.unsqueeze(-1), uj, ui)
            uv[rows, j] = torch.where(hit.unsqueeze(-1), ui, uj)
    if corner_dropout > 0.0:
        keep = (torch.rand(n, 4, device=uv.device) >= corner_dropout).to(uv.dtype)
        uv[..., 2] = uv[..., 2] * keep
    if detection_dropout > 0.0:
        seen = (torch.rand(n, 1, device=uv.device) >= detection_dropout).to(uv.dtype)
        uv[..., 2] = uv[..., 2] * seen

    assert 0.0 <= output_scale <= 1.0
    if association_probability:
        map_p_cam = map_corners_b @ R_bc
        map_uv = pinhole_project_norm(
            map_p_cam,
            fx,
            fy,
            cx,
            cy,
            width,
            height,
            coordinate_limit,
            angular_fallback_blend,
        ).reshape(n, 4, 3)
        uv = _associated_gate_or_map_fallback(
            env,
            command_name,
            gate_attr,
            uv,
            map_uv,
            map_p_cam,
            association_probability,
            association_edge_bins_px,
            detector_rate_hz,
            detection_hold_s,
            fx,
            fy,
            cx,
            cy,
            width,
            height,
        )
    return output_scale * uv.reshape(n, -1)


def _gate_map_position_error(
    env: ManagerBasedRLEnv,
    key: str,
    n: int,
    sigma_m: float,
    tau_s: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Advance one shared OU map-position error at most once per control step."""
    state_name = f"_gate_map_error_{key}"
    step_name = f"_gate_map_error_step_{key}"
    state = getattr(env, state_name, torch.zeros(n, 3, device=device, dtype=dtype))
    previous_step = getattr(
        env, step_name, torch.full((n,), -1, device=device, dtype=torch.long)
    )
    step = env.episode_length_buf
    update = step != previous_step
    alpha = math.exp(-env.step_dt / max(tau_s, 1e-3))
    proposal = alpha * state + math.sqrt(max(1.0 - alpha * alpha, 0.0)) * (
        sigma_m * torch.randn_like(state)
    )
    state = torch.where(update.unsqueeze(-1), proposal, state)
    state = torch.where((step == 0).unsqueeze(-1), torch.zeros_like(state), state)
    setattr(env, state_name, state)
    setattr(env, step_name, torch.where(update, step, previous_step))
    return state


def _associated_gate_or_map_fallback(
    env: ManagerBasedRLEnv,
    command_name: str,
    gate_attr: str,
    detector_uv: torch.Tensor,
    map_uv: torch.Tensor,
    map_p_cam: torch.Tensor,
    association_probability: tuple[tuple[float, ...], ...],
    edge_bins_px: tuple[float, ...],
    detector_rate_hz: float,
    hold_s: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
) -> torch.Tensor:
    """Reproduce the live detector-hold/map-fallback observation branch."""
    n, device = env.num_envs, map_uv.device
    table = torch.tensor(association_probability, device=device, dtype=map_uv.dtype)
    bins = torch.tensor(edge_bins_px, device=device, dtype=map_uv.dtype)
    assert table.shape == (5, 5) and bins.shape == (4,)
    assert detector_rate_hz > 0.0 and hold_s >= 0.0

    u, v, visible = pinhole_project(map_p_cam, fx, fy, cx, cy, width, height)
    pixels = torch.stack([u, v], dim=-1)
    edges = torch.linalg.vector_norm(torch.roll(pixels, -1, 1) - pixels, dim=-1)
    inside = visible.sum(dim=1).long().clamp(0, 4)
    edge_bin = torch.bucketize(edges.mean(dim=1), bins).clamp(0, 4)
    probability = table[inside, edge_bin]

    prefix = f"_gate_association_{gate_attr}"
    cached_uv = getattr(env, f"{prefix}_uv", torch.zeros_like(detector_uv))
    cached_time = getattr(
        env,
        f"{prefix}_time",
        torch.full((n,), -torch.inf, device=device, dtype=map_uv.dtype),
    )
    cached_frame = getattr(
        env, f"{prefix}_frame", torch.full((n,), -1, device=device, dtype=torch.long)
    )
    cached_gate = getattr(
        env, f"{prefix}_gate", torch.full((n,), -1, device=device, dtype=torch.long)
    )

    step = env.episode_length_buf
    now = step.to(map_uv.dtype) * env.step_dt
    frame = torch.floor(now * detector_rate_hz).long()
    gate = env.command_manager.get_term(command_name).next_gate_idx.long()
    gate_changed = (gate != cached_gate) | (step == 0)
    new_frame = (frame != cached_frame) | gate_changed
    associated = new_frame & (torch.rand(n, device=device) < probability)
    cached_uv = torch.where(associated[:, None, None], detector_uv, cached_uv)
    cached_time = torch.where(associated, now, cached_time)
    cached_time = torch.where(gate_changed & ~associated, -torch.inf, cached_time)
    cached_frame = torch.where(new_frame, frame, cached_frame)
    cached_gate = gate
    use_detection = now - cached_time <= hold_s

    setattr(env, f"{prefix}_uv", cached_uv)
    setattr(env, f"{prefix}_time", cached_time)
    setattr(env, f"{prefix}_frame", cached_frame)
    setattr(env, f"{prefix}_gate", cached_gate)
    return torch.where(use_detection[:, None, None], cached_uv, map_uv)


# ---------------------------------------------------------------------------
# 106B-ported observation terms (world-frame state + gate geometry)
#
# The successful 106B/Q1 PPO policy observes a 27-dim vector:
#   [lin_vel_w(3) | rotmat body->world, column-major(9) | ang_vel_w(3) |
#    gate_rpos_b(3) | next_gate_pos_g(3) | gate_rotmat_2col_w(6)]
# The terms below provide the pieces that did not exist in this repo.
# ---------------------------------------------------------------------------

def root_lin_vel_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root linear velocity in the world frame. Shape: ``(num_envs, 3)``."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_lin_vel_w


def root_ang_vel_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root angular velocity in the world frame. Shape: ``(num_envs, 3)``."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_ang_vel_w


def root_rotmat_cols_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Body→world rotation matrix flattened COLUMN-major: ``[col0 | col1 | col2]``.

    This matches the 106B ``MultirotorBase.get_rotation_matrix`` layout that
    the ported Q1 policy (and its deployment bridge) expect — do not change
    to row-major independently. Shape: ``(num_envs, 9)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    rotmat = math_utils.matrix_from_quat(asset.data.root_quat_w)  # (N, 3, 3)
    return rotmat.transpose(-2, -1).reshape(-1, 9)


def target_gate_rotmat_2col_w(
    env: ManagerBasedRLEnv,
    command_name: str,
) -> torch.Tensor:
    """First two columns of the target gate's rotation matrix in world frame.

    The gate's local x- and y-axes expressed in world coordinates, flattened
    to a 6-vector — the 106B ``next_gate_rot_mat_2col`` observation.
    Shape: ``(num_envs, 6)``.
    """
    gate_quat_w = env.command_manager.get_term(command_name).command[:, 3:7]
    n = gate_quat_w.shape[0]
    e_x = torch.tensor([1.0, 0.0, 0.0], device=gate_quat_w.device).expand(n, 3)
    e_y = torch.tensor([0.0, 1.0, 0.0], device=gate_quat_w.device).expand(n, 3)
    col0 = math_utils.quat_apply(gate_quat_w, e_x)
    col1 = math_utils.quat_apply(gate_quat_w, e_y)
    return torch.cat([col0, col1], dim=-1)


def root_lin_vel_b_clamped(
    env: ManagerBasedRLEnv,
    max_speed: float = 8.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Body-frame velocity, saturated the way the deployed estimator saturates.

    Measured over the eleven recorded laps: ``est.v`` never exceeds 8.17 m/s and
    sits exactly at 8.00 in 10.4% of in-race samples, while the drone's real
    leg-average speed reaches 14.8 m/s. The speedometer is clipped, and a policy
    trained on the simulator's true velocity would be relying on a channel that
    goes flat exactly when it matters — on the fast legs, and on any lap quick
    enough to be worth flying.

    Training against the clipped signal is the conservative direction: a policy
    that can fly without knowing its speed above 8 m/s also flies when the
    estimator is fixed, and the reverse is not true. The magnitude is clipped
    while the direction is preserved, which is what the estimator does.

    Args:
        env: The RL environment instance.
        max_speed: Saturation speed (m/s). The measured clamp is 8.0.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Body-frame velocity with clipped magnitude. Shape: ``(num_envs, 3)``.
    """
    vel_b = root_lin_vel_b(env, asset_cfg)
    speed = torch.norm(vel_b, dim=-1, keepdim=True)
    scale = (max_speed / speed.clamp_min(1e-6)).clamp_max(1.0)
    return vel_b * scale


def gate_geometry_ego(
    env: ManagerBasedRLEnv,
    command_name: str,
    fix_available: float = 0.825,
    fix_noise_m: float = 0.35,
    max_fix_age_s: float = 0.75,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Both gates as ego-frame geometry, built only from what deploy can measure.

    The corner observation this replaces asked for something the race does not
    provide. Measured over all 17,906 recorded frames of the eleven laps, the
    ``corners`` field is *always* exactly four points — one gate, never two — so
    a ``next_gate_uv`` term is 12 dimensions of pure simulator ground truth, and
    a policy that leans on it has no deployable counterpart.

    What the drone genuinely has, and what this is assembled from:

    * **attitude** (``att``, present in 100% of frames), whose yaw is in the
      track frame — at t=0 of ``good_01`` the pad-seated drone reads yaw -0.0
      while gate 1 lies at bearing -0.006;
    * **which gate is next** (``race.active_gate_index``, 100%);
    * **the track map**, which is now the simulator's own config rather than a
      reconstruction;
    * **a relative fix to the gate it is flying at** (``est.p``, 82.5% of
      in-race frames; ``pnp`` 61.0%).

    Given those, the vector to the NEXT gate is not ground truth but arithmetic:
    ``next_b = R_body_from_world · (map[next] − map[target]) + target_b``. Only
    the map difference and the attitude are needed on top of the one fix the
    detector already provides — which is exactly how ``q2former.track.RouteGuide``
    localizes in the live stack.

    Because both vectors ride on that single fix, its error is COMMON to them,
    and the same draw is added to both rather than two independent draws. Gate
    *facings* carry no fix error at all: they come from the map and the AHRS,
    both always available.

    When the fix drops, the last one is held and its age reported, as the
    deployment's ``est.age`` does; past ``max_fix_age_s`` the vectors are zeroed
    and the validity flag goes to 0, so the policy is told it is flying blind
    rather than being fed a stale number it cannot distinguish from a fresh one.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the gate poses.
        fix_available: Per-step probability the relative fix is present.
            Measured 0.825 for ``est``; use 0.61 to model PnP-only.
        fix_noise_m: Standard deviation of the fix error (m), applied in the
            body frame and shared by both gate vectors.
        max_fix_age_s: How long a dropped fix is dead-reckoned before the
            observation declares itself invalid.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        ``(num_envs, 14)`` — target centre (3), next centre (3), target facing
        (3), next facing (3), fix-valid flag (1), normalized fix age (1).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name)
    device = asset.device

    quat_inv = math_utils.quat_inv(asset.data.root_quat_w)
    target_pos_w, target_quat_w = cmd.command[:, :3], cmd.command[:, 3:7]
    next_pos_w, next_quat_w = cmd.next_gate[:, :3], cmd.next_gate[:, 3:7]

    target_b = math_utils.quat_apply(quat_inv, target_pos_w - asset.data.root_pos_w)
    next_b = math_utils.quat_apply(quat_inv, next_pos_w - asset.data.root_pos_w)

    # A gate's facing is its own +x axis, carried into the body frame. Map plus
    # AHRS, so it is available whenever the drone is powered.
    forward = torch.tensor([1.0, 0.0, 0.0], device=device).expand(env.num_envs, 3)
    target_face_b = math_utils.quat_apply(quat_inv, math_utils.quat_apply(target_quat_w, forward))
    next_face_b = math_utils.quat_apply(quat_inv, math_utils.quat_apply(next_quat_w, forward))

    # One fix, one error, both vectors.
    error = torch.randn(env.num_envs, 3, device=device) * fix_noise_m
    target_b = target_b + error
    next_b = next_b + error

    if not hasattr(env, "_gate_fix_state"):
        env._gate_fix_state = {
            "target": torch.zeros(env.num_envs, 3, device=device),
            "next": torch.zeros(env.num_envs, 3, device=device),
            "age": torch.full((env.num_envs,), float("inf"), device=device),
        }
    state = env._gate_fix_state
    # A reset invalidates the held fix: the drone is somewhere else now.
    if hasattr(env, "episode_length_buf"):
        just_reset = env.episode_length_buf == 0
        state["age"] = torch.where(just_reset, torch.full_like(state["age"], float("inf")), state["age"])

    fresh = torch.rand(env.num_envs, device=device) < fix_available
    state["target"] = torch.where(fresh.unsqueeze(-1), target_b, state["target"])
    state["next"] = torch.where(fresh.unsqueeze(-1), next_b, state["next"])
    state["age"] = torch.where(fresh, torch.zeros_like(state["age"]), state["age"] + env.step_dt)

    valid = state["age"] <= max_fix_age_s
    held_target = state["target"] * valid.unsqueeze(-1)
    held_next = state["next"] * valid.unsqueeze(-1)
    age_norm = (state["age"] / max_fix_age_s).clamp(0.0, 1.0)

    return torch.cat(
        [held_target, held_next, target_face_b, next_face_b,
         valid.float().unsqueeze(-1), age_norm.unsqueeze(-1)],
        dim=-1,
    )
