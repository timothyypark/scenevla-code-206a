# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Target-gate corners from GatePoseNet-MG instead of detector + association + map.

Drop-in for ``gate_uv``: the same ``(u, v, vis)`` x 4 layout in Isaac gate-local
order and ``[0, 1]`` normalisation. The net's TARGET query (argmax
``target_logit``) supplies OUTER corners TL/TR/BR/BL; the policy's contract is
the INNER opening, so they are shrunk toward the predicted fly-through centre by
the inner/outer ratio (0.75 / 1.35 for the AI-GP gate) -- exact for a
fronto-parallel square, a few pixels off when oblique -- and reindexed
``[1, 0, 3, 2]`` like the detector. The net runs at the 30 Hz camera rate and
its outputs are held between frames; its ego input is the camera-optical
velocity, optionally carrying the same VIO velocity error the drift model uses.

Drift model (``vio_vel_sigma_mps`` > 0): the KF ego error that places the
look-ahead gate from the map is advanced exactly as in
:func:`gate_corners_live` and snapped whenever the net reports a confident,
visible target (the stack would fuse its gate positions as fixes), so the
look-ahead channel drifts like the flown estimate while the TARGET channel
depends only on ego motion.
"""

from __future__ import annotations

import math

import torch

from drone_racer.perception.gpn import GatePoseNetRunner, camera_optical_ego, canonical_tltrbrbl
from drone_racer.utils.gate_keypoint_projector import body_camera_rotation

from drone_racer.vio.observations import _advance_kf_ego_error, _snap_kf_ego_error

_ISAAC = [1, 0, 3, 2]


def gate_corners_gpn(
    env,
    command_name: str,
    gate_attr: str,
    fx: float, fy: float, cx: float, cy: float, width: int, height: int, tilt_deg: float,
    camera_name: str = "fpv",
    tick_hz: float = 30.0,
    shrink: float = 0.75 / 1.35,
    presence_min: float = 0.5,
    vio_vel_sigma_mps: float = 0.0,
    vio_vel_tau_s: float = 1.5,
    vio_vel_bound_mps: float = 0.9,
    fix_visible_frac: float = 0.3,
    output_scale: float = 1.0,
) -> torch.Tensor:
    n, device = env.num_envs, env.device
    run = getattr(env, "_gpn", None)
    if run is None:
        run = GatePoseNetRunner(n, device)
        env._gpn = run
        env._gpn_r_bc = body_camera_rotation(tilt_deg).to(device)
        env._gpn_last_frame = torch.full((n,), -1, dtype=torch.long, device=device)
        env._live_stats = {"ticks": 0, "frames_with_det": 0, "associated": 0, "steps": 0, "used_det": 0}
    step = env.episode_length_buf
    now = step.float() * env.step_dt
    frame = torch.floor(now * tick_hz).long()
    reset = step == 0
    tick = (frame != env._gpn_last_frame) | reset
    env._gpn_last_frame = torch.where(tick, frame, env._gpn_last_frame)

    vel_b = None
    if vio_vel_sigma_mps > 0.0:
        _advance_kf_ego_error(env, "ego", n, vio_vel_sigma_mps, vio_vel_tau_s, vio_vel_bound_mps, device)
        vel_b = env.scene["robot"].data.root_lin_vel_b + env._live_kf_verr_ego
    ego = camera_optical_ego(env, env._gpn_r_bc, 1.0 / tick_hz, vel_b)
    idx = torch.nonzero(tick, as_tuple=False).flatten()
    out = run.step(env.scene[camera_name].data.output["rgb"], ego, idx, reset)

    rows = torch.arange(n, device=device)
    q = out["target_logit"].argmax(-1)
    corners = canonical_tltrbrbl(out["corners_uv"][rows, q])  # (n,4,2) OUTER, image TL/TR/BR/BL
    centre = out["center_uv"][rows, q].unsqueeze(1)
    inner = (centre + shrink * (corners - centre))[:, _ISAAC]
    presence = torch.sigmoid(out["presence_logit"][rows, q])
    vis_frac = out["visible_frac"][rows, q]
    in_frame = (inner[..., 0] >= 0) & (inner[..., 0] < 1) & (inner[..., 1] >= 0) & (inner[..., 1] < 1)
    vis = (in_frame & (presence >= presence_min).unsqueeze(-1)).float()
    uv = inner.clamp(0.0, 1.0)

    if vio_vel_sigma_mps > 0.0:
        fix = tick & (presence >= presence_min) & (vis_frac >= fix_visible_frac)
        if bool(fix.any()):
            _snap_kf_ego_error(env, "ego", fix, 0.3, 0.1)

    st = env._live_stats
    st["steps"] += n
    st["ticks"] += int(idx.numel())
    st["frames_with_det"] += int(((presence >= presence_min) & tick).sum())
    st["used_det"] += int((vis.sum(-1) > 0).sum())
    return output_scale * torch.cat([uv, vis.unsqueeze(-1)], dim=-1).reshape(n, -1)


__all__ = ["gate_corners_gpn"]
