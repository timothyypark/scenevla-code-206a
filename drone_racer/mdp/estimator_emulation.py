# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Deployment-estimator emulation for the 27-dim observation.

The Q2 vision bridge (policy_pilot VisionSource + perception StateEstimator)
does not produce i.i.d.-Gaussian errors: velocity leaks between vision
anchors, the gate-relative position COASTS on integrated velocity whenever
detections drop (monocular range floors out inside ~2.5 m — exactly at
passages), map offsets are constant per gate, and yaw drifts slowly. These
terms reproduce those error DYNAMICS on top of ground truth, so a policy
fine-tuned against them sees the same observation process it will fly with.

Error-model calibration (live/offline measurements, 2026-07-25/26):
  velocity RMS ~0.8 m/s with anchor-correction jumps; detection availability
  ~70% with dropouts near gates; map absolute error ~0.5 m/gate (map RMS
  1.62 m over the course); attitude tilt ~3 deg correlated, yaw drift slow.
"""

from __future__ import annotations

import torch

from isaaclab.assets import RigidObject
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

from .observations import (
    next_gate_pos_g,
    root_ang_vel_w,
    root_lin_vel_w,
    root_rotmat_cols_w,
    target_gate_rotmat_2col_w,
    target_pos_b,
)

# error-model constants (measured; see module docstring)
P_DROP = 0.02          # per-step P(anchored -> dropped)
P_REACQUIRE = 0.15     # per-step P(dropped -> anchored)
RANGE_FLOOR_M = 2.5    # monocular ranging floor: force dropout inside this
V_ERR_ANCHORED = 0.15  # velocity error std while anchored (m/s)
V_WALK = 0.30          # velocity error random walk (m/s/sqrt(s)) while dropped
V_LEAK = 0.25          # fraction/s of true velocity leaking out of the estimate
COAST_SNAP = 0.5       # per-step coast-error retention on re-anchor
MAP_OFF_STD = 0.5      # per-gate constant map offset std (m)
N2N_STD = 0.3          # next-to-next map error std (m)
YAW_WALK = 0.004       # yaw drift random walk (rad/sqrt(s))
YAW_MAX = 0.07         # yaw drift clamp (rad)
TILT_STD = 0.05        # OU tilt error stationary std (rad)
TILT_TAU = 2.0         # OU tilt time constant (s)
GYRO_STD = 0.1         # white gyro noise (rad/s)


def _state(env: ManagerBasedRLEnv, num_gates: int) -> dict:
    st = getattr(env, "_estemu", None)
    if st is None or st["map_off"].shape[1] != num_gates:
        n = env.num_envs
        dev = env.device
        st = {
            "last_step": -1,
            "anchored": torch.ones(n, dtype=torch.bool, device=dev),
            "v_err": torch.zeros(n, 3, device=dev),
            "coast_err": torch.zeros(n, 3, device=dev),
            "yaw_err": torch.zeros(n, device=dev),
            "tilt_err": torch.zeros(n, 2, device=dev),
            "map_off": MAP_OFF_STD * torch.randn(n, num_gates, 3, device=dev),
            "n2n_off": N2N_STD * torch.randn(n, num_gates, 3, device=dev),
            "gate_yaw_off": 0.05 * torch.randn(n, num_gates, device=dev),
        }
        env._estemu = st
    return st


def _advance(env: ManagerBasedRLEnv, command_name: str) -> dict:
    """Advance the latent error state once per policy step."""
    cmd = env.command_manager.get_term(command_name)
    num_gates = int(cmd.num_gates) if hasattr(cmd, "num_gates") else 17
    st = _state(env, num_gates)
    if st["last_step"] == int(env.common_step_counter):
        return st
    st["last_step"] = int(env.common_step_counter)

    n = env.num_envs
    dev = env.device
    dt = float(env.step_dt)
    asset: RigidObject = env.scene["robot"]

    # per-episode latents resample on reset
    fresh = env.episode_length_buf == 0
    if torch.any(fresh):
        k = int(fresh.sum())
        st["anchored"][fresh] = True
        st["v_err"][fresh] = 0.0
        st["coast_err"][fresh] = 0.0
        st["yaw_err"][fresh] = 0.0
        st["tilt_err"][fresh] = 0.0
        st["map_off"][fresh] = MAP_OFF_STD * torch.randn(
            k, num_gates, 3, device=dev)
        st["n2n_off"][fresh] = N2N_STD * torch.randn(
            k, num_gates, 3, device=dev)
        st["gate_yaw_off"][fresh] = 0.05 * torch.randn(
            k, num_gates, device=dev)

    # detection availability: Markov switching + forced dropout inside the
    # ranging floor (this is when the deployed tracker coasts)
    rpos_true = cmd.command[:, :3] - asset.data.root_pos_w[:, :3] \
        + env.scene.env_origins
    rng_true = torch.norm(rpos_true, dim=-1)
    u = torch.rand(n, device=dev)
    st["anchored"] = torch.where(
        st["anchored"], u > P_DROP, u < P_REACQUIRE)
    st["anchored"] = st["anchored"] & (rng_true > RANGE_FLOOR_M)

    anchored = st["anchored"]
    dropped = ~anchored
    sq = dt ** 0.5
    # velocity error: pulled small while anchored; walks + leaks while dropped
    v_true = asset.data.root_lin_vel_w
    st["v_err"][anchored] = (
        0.7 * st["v_err"][anchored]
        + V_ERR_ANCHORED * torch.randn(int(anchored.sum()), 3, device=dev))
    st["v_err"][dropped] = (
        st["v_err"][dropped]
        + V_WALK * sq * torch.randn(int(dropped.sum()), 3, device=dev)
        - V_LEAK * dt * v_true[dropped])
    # position coast: integrates velocity error while dropped, snaps back on
    # re-anchor
    st["coast_err"][dropped] += st["v_err"][dropped] * dt
    st["coast_err"][anchored] *= COAST_SNAP
    # attitude: yaw random walk (clamped), OU tilt
    st["yaw_err"] = torch.clamp(
        st["yaw_err"] + YAW_WALK * sq * torch.randn(n, device=dev),
        -YAW_MAX, YAW_MAX)
    st["tilt_err"] += (
        -st["tilt_err"] * dt / TILT_TAU
        + TILT_STD * ((2.0 * dt / TILT_TAU) ** 0.5)
        * torch.randn(n, 2, device=dev))
    return st


def _err_rotmat(st: dict) -> torch.Tensor:
    """World-frame error rotation from yaw drift + small tilt (small-angle)."""
    n = st["yaw_err"].shape[0]
    dev = st["yaw_err"].device
    rotvec = torch.stack(
        [st["tilt_err"][:, 0], st["tilt_err"][:, 1], st["yaw_err"]], dim=-1)
    angle = torch.norm(rotvec, dim=-1, keepdim=True).clamp_min(1e-8)
    axis = rotvec / angle
    quat = math_utils.quat_from_angle_axis(angle.squeeze(-1), axis)
    assert quat.shape == (n, 4)
    return math_utils.matrix_from_quat(quat.to(dev))


def estemu_lin_vel_w(
    env: ManagerBasedRLEnv,
    command_name: str = "target",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    st = _advance(env, command_name)
    return root_lin_vel_w(env, asset_cfg) + st["v_err"]


def estemu_ang_vel_w(
    env: ManagerBasedRLEnv,
    command_name: str = "target",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    st = _advance(env, command_name)
    v = root_ang_vel_w(env, asset_cfg)
    return v + GYRO_STD * torch.randn_like(v)


def estemu_rotmat_cols_w(
    env: ManagerBasedRLEnv,
    command_name: str = "target",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    st = _advance(env, command_name)
    true_cols = root_rotmat_cols_w(env, asset_cfg)          # (N, 9) col-major
    r_true = true_cols.reshape(-1, 3, 3).transpose(-2, -1)  # back to R
    r_hat = torch.bmm(_err_rotmat(st), r_true)
    return r_hat.transpose(-2, -1).reshape(-1, 9)


def estemu_target_pos_b(
    env: ManagerBasedRLEnv,
    command_name: str = "target",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    st = _advance(env, command_name)
    cmd = env.command_manager.get_term(command_name)
    asset: RigidObject = env.scene[asset_cfg.name]
    gi = cmd.next_gate_idx.long().clamp(
        max=st["map_off"].shape[1] - 1)
    off_w = st["map_off"][torch.arange(env.num_envs, device=env.device), gi] \
        - st["coast_err"]
    r_true = math_utils.matrix_from_quat(asset.data.root_quat_w)
    off_b = torch.bmm(r_true.transpose(-2, -1), off_w.unsqueeze(-1)).squeeze(-1)
    return target_pos_b(env, command_name=command_name,
                        asset_cfg=asset_cfg) + off_b


def estemu_next_gate_pos_g(
    env: ManagerBasedRLEnv,
    command_name: str = "target",
) -> torch.Tensor:
    st = _advance(env, command_name)
    cmd = env.command_manager.get_term(command_name)
    gi = cmd.next_gate_idx.long().clamp(max=st["n2n_off"].shape[1] - 1)
    off = st["n2n_off"][torch.arange(env.num_envs, device=env.device), gi]
    return next_gate_pos_g(env, command_name=command_name) + off


def estemu_gate_rotmat_2col_w(
    env: ManagerBasedRLEnv,
    command_name: str = "target",
) -> torch.Tensor:
    st = _advance(env, command_name)
    cols = target_gate_rotmat_2col_w(env, command_name)     # (N, 6)
    cmd = env.command_manager.get_term(command_name)
    gi = cmd.next_gate_idx.long().clamp(max=st["gate_yaw_off"].shape[1] - 1)
    yaw = st["gate_yaw_off"][torch.arange(env.num_envs, device=env.device), gi]
    c, s = torch.cos(yaw), torch.sin(yaw)
    x, y = cols[:, 0:3], cols[:, 3:6]
    # rotate both columns about world z by the per-gate map yaw error
    def rz(v: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [c * v[:, 0] - s * v[:, 1],
             s * v[:, 0] + c * v[:, 1],
             v[:, 2]], dim=-1)
    return torch.cat([rz(x), rz(y)], dim=-1)
