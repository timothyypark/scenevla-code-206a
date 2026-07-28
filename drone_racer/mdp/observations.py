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

import math
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg, ImuCfg, TiledCameraCfg

from drone_racer.utils.gate_keypoint_projector import body_camera_rotation, pinhole_project_norm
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
    lin_vel = asset.data.root_lin_vel_b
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
    ang_vel = asset.data.root_ang_vel_b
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
# Gate keypoint observations
# ---------------------------------------------------------------------------

def target_gate_keypoints_w(
    env: ManagerBasedRLEnv,
    command_name: str,
) -> torch.Tensor:
    """8 keypoints (4 inner + 4 outer corners) of the target gate in world frame.

    Flat layout: ``[ix0, iy0, iz0, ..., ix3, iy3, iz3, ox0, oy0, oz0, ..., ox3, oy3, oz3]``.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.

    Returns:
        Flattened keypoints. Shape: ``(num_envs, 24)``.
    """
    cmd_term = env.command_manager.get_term(command_name)
    return cmd_term.target_gate_keypoints_w.reshape(env.num_envs, -1)


def target_gate_inner_corners_w(
    env: ManagerBasedRLEnv,
    command_name: str,
) -> torch.Tensor:
    """4 inner corners of the target gate in world frame.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.

    Returns:
        Flattened inner corners. Shape: ``(num_envs, 12)``.
    """
    cmd_term = env.command_manager.get_term(command_name)
    return cmd_term.target_gate_inner_corners_w.reshape(env.num_envs, -1)


def target_gate_outer_corners_w(
    env: ManagerBasedRLEnv,
    command_name: str,
) -> torch.Tensor:
    """4 outer corners of the target gate in world frame.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.

    Returns:
        Flattened outer corners. Shape: ``(num_envs, 12)``.
    """
    cmd_term = env.command_manager.get_term(command_name)
    return cmd_term.target_gate_outer_corners_w.reshape(env.num_envs, -1)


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


def target_gate_keypoints_b(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """8 keypoints of the target gate in the drone's body frame.

    Useful for sim-to-real gate detection: the body-frame keypoints correspond
    directly to what a body-mounted camera would observe (modulo projection).

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Flattened keypoints in body frame. Shape: ``(num_envs, 24)``.
    """
    cmd_term = env.command_manager.get_term(command_name)
    return points_to_body_frame(env, cmd_term.target_gate_keypoints_w, asset_cfg)


def target_gate_inner_corners_b(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The target gate's opening, as its four corners in the drone's body frame.

    This is the gate's ground-truth SQUARE rather than a point: where a centre
    plus a rotation matrix says "aim here, the gate is turned like so", four
    corners say the same thing in the coordinates the drone must actually
    thread, and say it in the same form the deployment gate detector reports
    (``corners`` in the Q2 perception tuple). Size, aspect and skew of the
    quadrilateral carry range and bearing implicitly, so nothing is lost by
    dropping the separate centre/orientation terms.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Flattened inner corners in body frame. Shape: ``(num_envs, 12)``.
    """
    cmd_term = env.command_manager.get_term(command_name)
    return points_to_body_frame(env, cmd_term.target_gate_inner_corners_w, asset_cfg)


def next_gate_inner_corners_b(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The LOOK-AHEAD gate's opening as four body-frame corners.

    Same square as :func:`target_gate_inner_corners_b`, one gate further along.
    The Q2 failure mode this addresses is specific and measured: through the
    turn after each gate the following gate leaves the field of view for 1-2 s
    (docs/CONTINUE_HERE.md in the qualifier repo), and a policy that only ever
    saw the current gate has nothing to fly toward across that gap. Carrying
    the next square lets the turn be planned while the current gate is still
    the target.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the gate poses.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Flattened inner corners in body frame. Shape: ``(num_envs, 12)``.
    """
    cmd_term = env.command_manager.get_term(command_name)
    return points_to_body_frame(env, cmd_term.next_gate_inner_corners_w, asset_cfg)


def target_gate_outer_corners_b(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """4 outer corners of the target gate in the drone's body frame.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Flattened outer corners in body frame. Shape: ``(num_envs, 12)``.
    """
    cmd_term = env.command_manager.get_term(command_name)
    return points_to_body_frame(env, cmd_term.target_gate_outer_corners_w, asset_cfg)


# ---------------------------------------------------------------------------
# Camera-projected 2D keypoints  (requires tiled_camera in scene)
# ---------------------------------------------------------------------------

def target_gate_keypoints_2d(
    env: ManagerBasedRLEnv,
    command_name: str,
    camera_name: str = "tiled_camera",
    hfov_deg: float = 90.0,
) -> torch.Tensor:
    """Target gate keypoints projected to normalised camera pixel coordinates.

    Returns ``(u, v)`` pairs normalised to ``[0, 1]`` for each of the
    8 keypoints (4 inner + 4 outer corners), plus a visibility flag per
    keypoint. Total output per env: ``8 * 3 = 24`` (``u, v, visible``).

    Points behind the camera or outside the image are marked ``visible=0``
    and their ``(u, v)`` is clamped to ``[0, 1]``.

    .. note::
        This observation requires ``tiled_camera`` to be active in the
        scene. By default, ``_common_post_init`` sets it to ``None``; use
        a PLAY config (e.g. v5) or override ``__post_init__`` to keep it.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        camera_name: Scene entity key for the tiled camera.
        hfov_deg: Horizontal field-of-view fallback (degrees).

    Returns:
        Tensor of shape ``(num_envs, 24)`` — ``[u0, v0, vis0, ..., u7, v7, vis7]``.
    """
    cam = env.scene[camera_name]
    cam_pos = cam.data.pos_w     # (N, 3)
    cam_quat = cam.data.quat_w   # (N, 4)
    w = float(cam.cfg.width)
    h = float(cam.cfg.height)

    K = None
    if hasattr(cam.data, "intrinsic_matrices") and cam.data.intrinsic_matrices is not None:
        K = cam.data.intrinsic_matrices  # (N, 3, 3)

    cmd_term = env.command_manager.get_term(command_name)
    kp_w = cmd_term.target_gate_keypoints_w  # (N, 8, 3)

    n = env.num_envs
    R_wc = math_utils.matrix_from_quat(cam_quat)   # (N, 3, 3)
    R_cw = R_wc.transpose(1, 2)                     # (N, 3, 3)

    kp_rel = kp_w - cam_pos.unsqueeze(1)            # (N, 8, 3)
    kp_cam = torch.bmm(
        kp_rel.reshape(n * 8, 1, 3),
        R_cw.unsqueeze(1).expand(-1, 8, -1, -1).reshape(n * 8, 3, 3).transpose(1, 2),
    ).reshape(n, 8, 3)

    if K is not None:
        fx = K[:, 0, 0].unsqueeze(1)  # (N, 1)
        fy = K[:, 1, 1].unsqueeze(1)
        cx = K[:, 0, 2].unsqueeze(1)
        cy = K[:, 1, 2].unsqueeze(1)
    else:
        fx = fy = (w / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
        cx, cy = w / 2.0, h / 2.0

    # Projection convention (incl. the v = cy - fy*Y/d sign) documented in
    # utils/gate_keypoint_projector.py.
    return pinhole_project_norm(kp_cam, fx, fy, cx, cy, w, h).reshape(n, -1)


def target_gate_keypoints_2d_virtual(
    env: ManagerBasedRLEnv,
    command_name: str,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    tilt_deg: float,
) -> torch.Tensor:
    """Target gate keypoints projected through a virtual body-mounted pinhole.

    Same output layout as :func:`target_gate_keypoints_2d` — 8 keypoints as
    normalised ``(u, v, visible)`` triples — but computed analytically from the
    drone root pose and explicit intrinsics: the camera sits at the root
    origin with its boresight pitched ``tilt_deg`` up from body +X (rotation
    about body +Y). No scene camera and no renderer, so it runs batched in
    headless vectorised training.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        fx: Focal length in pixels (horizontal).
        fy: Focal length in pixels (vertical).
        cx: Principal point in pixels (horizontal).
        cy: Principal point in pixels (vertical).
        width: Image width in pixels.
        height: Image height in pixels.
        tilt_deg: Camera up-tilt from the body x-axis, in degrees.

    Returns:
        Tensor of shape ``(num_envs, 24)`` — ``[u0, v0, vis0, ..., u7, v7, vis7]``.
    """
    n = env.num_envs
    kp_b = target_gate_keypoints_b(env, command_name).reshape(n, 8, 3)
    R_bc = body_camera_rotation(tilt_deg).to(device=kp_b.device, dtype=kp_b.dtype)
    kp_cam = kp_b @ R_bc  # row-vector form of p_cam = R_bc.T @ p_body
    return pinhole_project_norm(kp_cam, fx, fy, cx, cy, width, height).reshape(n, -1)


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
