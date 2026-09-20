# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Observation terms that read the REAL detector instead of a noise model.

:func:`gate_corners_live` is a drop-in replacement for
:func:`drone_racer.mdp.observations.gate_corners_image` on the *target* gate: it
renders nothing new (the env already carries an FPV ``TiledCamera``), runs the
deployed YOLO26 gate-keypoint model on the rendered frame, and returns the same
``(u, v, vis)`` corner triples the analytic term produces — so a policy trained
on projected corners can be fine-tuned on genuine perception without any change
to its observation contract.

It reproduces the deploy-time behaviour of the target-gate channel
(``aigp-q2-grantdev/q2ppo/fly.py``): a fresh detection is used immediately; a
missed frame holds the last detection for a short window; past that window the
gate is placed from the map projection (here the clean analytic corners). The
look-ahead gate is never detected at deploy, so it keeps using the analytic
term unchanged.
"""

from __future__ import annotations

import math

import isaaclab.utils.math as math_utils
import numpy as np
import torch

from drone_racer.mdp.observations import (
    _gate_map_position_error,
    gate_corners_image,
    points_to_body_frame,
)
from drone_racer.utils.gate_keypoint_projector import (
    body_camera_rotation,
    pinhole_project,
)


def gate_corners_live(
    env,
    command_name: str,
    gate_attr: str,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    tilt_deg: float,
    camera_name: str = "fpv",
    model_path: str = "/home/richik.pal/Desktop/Richik/aigp-q2-grantdev/models/yolo26n-pose-gate.pt",
    conf: float = 0.25,
    keypoint_conf: float = 0.15,
    hold_steps: int = 10,
    detector_blend_warmup_steps: int = 0,
    associate: bool = True,
    assoc_tol: float = 0.15,
    assoc_mode: str = "deploy",
    assoc_ratio: float = 0.35,
    assoc_ratio_per_s: float = 0.0,
    assoc_ratio_max: float = 1.0,
    detector_rate_hz: float = 30.0,
    hold_s: float = 0.1,
    ego_noise_m: float = 0.0,
    ego_noise_tau_s: float = 1.0,
    ego_noise_key: str = "ego",
    ego_model: str = "kf",
    vio_vel_sigma_mps: float = 0.0,
    vio_sigma_warmup_steps: int = 0,
    vio_vel_tau_s: float = 1.5,
    vio_vel_bound_mps: float = 0.9,
    fix_residual_frac: float = 0.3,
    fix_residual_m: float = 0.1,
    output_scale: float = 1.0,
    coordinate_limit: float = 1.0,
    angular_fallback_blend: float = 0.0,
    clamp_output: bool = True,
) -> torch.Tensor:
    """Target-gate corners from the live detector, associated as at deploy.

    ``ego_model="kf"`` (default) is the estimator the flown stack has: a
    VIO+KF ego pose whose error is a random walk while coasting and is
    SNAPPED whenever a detection is associated (the PnP measurement update).
    Velocity error is AR(1) with stationary sigma ``vio_vel_sigma_mps``
    (measured 0.26 m/s, ``docs/Q2_PPO_TRAINING_HANDOFF.md`` sec. 8), time
    constant ``vio_vel_tau_s``, hard bound ``vio_vel_bound_mps`` (0.9 m/s);
    position error integrates it; on every accepted association the position
    error collapses to ``fix_residual_frac`` of itself plus
    ``fix_residual_m`` of fresh noise (the fix's own PnP error); on the pad it
    is zero (startup alignment). ``vio_vel_sigma_mps = 0`` is a perfect ego
    estimate. The same offset moves every gate's map projection -- the
    fallback corners, the association projections and (via the shared
    ``ego_noise_key`` state) the look-ahead term. ``ego_model="ou"`` is the
    stationary Ornstein-Uhlenbeck offset below, kept for reference: it makes
    the map jump between truth (on a detection) and a fixed-size error, which
    no estimator does, and it floors the un-fine-tuned policy at 0% (E18).

    ``ego_noise_m`` > 0 places the map through a DRIFTING ego estimate, as the
    flown stack does (OpenVINS + KF: 0.43 m median / 0.45 m RMSE / 0.7 m p95
    position error, ``docs/OPENVINS_ESTIMATOR_HANDOFF.md``): one shared
    Ornstein-Uhlenbeck body-frame offset (sigma ``ego_noise_m``, time constant
    ``ego_noise_tau_s``) moves the map projection of EVERY gate together -- the
    fallback corners the policy sees AND the projections detections are
    associated against, so association gets harder exactly as it does at
    deploy. Share ``ego_noise_key`` with the look-ahead term so both gates are
    placed through the same estimate. Detections themselves are never shifted:
    the camera sees where the gate really is.

    ``assoc_mode``:

    * ``"deploy"`` (default) — the rule the flown stack uses
      (``perception/map_localizer.py::associate``): every unpassed gate is
      projected through the map; every confident detection is scored against
      every gate by the summed squared pixel error of its four corners; a pair
      is admissible only if ``sqrt(cost / 8) / mean_detected_edge_px <= 0.35``
      (calibrated on q2_run_1's accepted associations, rejecting the 0.64
      catastrophe); a GLOBAL Hungarian assignment then pairs detections to
      gates, so a detection cannot be claimed by two gates and the look-ahead
      gate's detection cannot be handed to the target. The target channel uses
      the detection assigned to the target gate, if any. Confidence never
      enters. ``assoc_ratio_per_s`` > 0 makes the gate grow with the time since
      the last accepted fix (any gate): ``min(assoc_ratio + per_s * age,
      assoc_ratio_max)`` -- the behaviour of a covariance-scaled gate, since
      the ego uncertainty grows ~linearly while coasting and collapses on a
      fix; the flown stack knows that age, so it is deploy-realisable.
      The detector ticks at ``detector_rate_hz`` (30 Hz camera under
      100 Hz control) and an accepted detection is held for ``hold_s`` (0.1 s,
      then the map projection takes over); a gate pass invalidates the cache.
    * ``"nearest"`` — the first-cut rule: the detection whose centre is nearest
      the map-projected target, within ``assoc_tol`` (normalised units),
      ticking every step and held ``hold_steps``.
    * ``associate=False`` — the pre-fix behaviour, the highest-confidence
      detection labelled as the target. On a multi-gate course that is
      routinely a DIFFERENT gate (the descent to gate 2 drops gate 2 off-frame
      while gate 3 is big and confident): 1.06 gates vs 15.1 associated.

    Returns ``(num_envs, 12)`` = ``[u0, v0, vis0, ..., u3, v3, vis3]`` in the
    same Isaac gate-local order and ``[0, 1]`` normalisation as
    :func:`gate_corners_image`. ``detector_blend_warmup_steps`` anneals the
    output from the clean map projection to the live channel over that many
    policy steps (``env.common_step_counter``, +1 per policy step); ``0`` is
    fully live from the first step (evaluation).
    """
    n = env.num_envs
    device = env.device

    # --- lazy one-time detector (one GPU model shared across all envs) --------
    detector = getattr(env, "_live_detector", None)
    if detector is None:
        from drone_racer.perception import LiveDetectorConfig, LiveGateDetector

        detector = LiveGateDetector(
            LiveDetectorConfig(
                model_path=model_path,
                conf=conf,
                keypoint_conf=keypoint_conf,
                width=int(width),
                height=int(height),
            ),
            device=device,
        )
        env._live_detector = detector
        env._live_stats = {
            "ticks": 0,
            "frames_with_det": 0,
            "associated": 0,
            "steps": 0,
            "used_det": 0,
        }

    # --- the ego estimate the map is projected through --------------------------
    if ego_model == "kf":
        # drift curriculum: sigma_v ramps 0 -> target over vio_sigma_warmup_steps
        # policy steps (env.common_step_counter, +1 per step; 0 = no ramp)
        sigma_now = vio_vel_sigma_mps
        if vio_sigma_warmup_steps > 0:
            w = min(
                max(
                    float(getattr(env, "common_step_counter", 0))
                    / float(vio_sigma_warmup_steps),
                    0.0,
                ),
                1.0,
            )
            sigma_now = w * vio_vel_sigma_mps
        _advance_kf_ego_error(
            env, ego_noise_key, n, sigma_now, vio_vel_tau_s, vio_vel_bound_mps, device
        )
        # any positive value: gate_corners_image then CONSUMES the published
        # state for this step instead of advancing its own OU process
        eff_ego_noise_m = 1.0
    else:
        eff_ego_noise_m = ego_noise_m
        sigma_now = 0.0

    # --- analytic corners through that estimate: the map-projection fallback ----
    # Same geometry the policy trained on, every detector-noise channel off.
    map_uv = gate_corners_image(
        env,
        command_name,
        gate_attr,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        width=width,
        height=height,
        tilt_deg=tilt_deg,
        bearing_mrad=(0.0, 0.0),
        range_frac=(0.0, 0.0),
        far_range_m=20.0,
        ego_noise_m=eff_ego_noise_m,
        ego_noise_tau_s=ego_noise_tau_s,
        ego_noise_key=ego_noise_key,
        # off-screen / undetected corners encoded exactly as in training (bearing fallback)
        coordinate_limit=coordinate_limit,
        angular_fallback_blend=angular_fallback_blend,
    ).reshape(n, 4, 3)

    rgb = env.scene[camera_name].data.output["rgb"]  # (n, H, W, C) uint8, GPU
    stats = env._live_stats
    stats["steps"] += n

    if associate and assoc_mode == "deploy":
        live = _deploy_associated_target(
            env,
            command_name,
            detector,
            rgb,
            map_uv,
            fx,
            fy,
            cx,
            cy,
            width,
            height,
            tilt_deg,
            assoc_ratio,
            detector_rate_hz,
            hold_s,
            stats,
            eff_ego_noise_m,
            ego_noise_tau_s,
            ego_noise_key,
            ratio_per_s=assoc_ratio_per_s,
            ratio_max=assoc_ratio_max,
            snap=(ego_model == "kf" and sigma_now > 0.0),
            fix_residual_frac=fix_residual_frac,
            fix_residual_m=fix_residual_m,
        )
    else:
        # ---- legacy every-step paths (nearest-centre association, or none) ----
        if associate:
            expected = map_uv[..., :2].mean(dim=1)  # (n, 2)
            target_in_frame = (map_uv[..., 2] > 0.5).any(dim=1)  # (n,)
            det_uv, detected = detector.detect(
                rgb, expected_uv=expected, assoc_tol=assoc_tol
            )
            detected = detected.to(device) & target_in_frame
        else:
            det_uv, detected = detector.detect(rgb)  # highest-confidence
            detected = detected.to(device)
        det_uv = det_uv.to(device)
        stats["ticks"] += n
        stats["associated"] += int(detected.sum())

        prefix = "_live_target"
        last_uv = getattr(env, f"{prefix}_uv", torch.zeros(n, 4, 3, device=device))
        age = getattr(
            env,
            f"{prefix}_age",
            torch.full((n,), 10_000, dtype=torch.long, device=device),
        )
        if hasattr(env, "episode_length_buf"):
            just_reset = env.episode_length_buf == 0
            age = torch.where(just_reset, torch.full_like(age, 10_000), age)
        new_uv = torch.where(detected.view(n, 1, 1), det_uv, last_uv)
        age = torch.where(detected, torch.zeros_like(age), age + 1)
        held_valid = age < hold_steps
        live = torch.where(held_valid.view(n, 1, 1), new_uv, map_uv)
        stats["used_det"] += int(held_valid.sum())
        setattr(env, f"{prefix}_uv", new_uv)
        setattr(env, f"{prefix}_age", age)

    # Anneal perception in: clean map projection -> full detector over training.
    if detector_blend_warmup_steps > 0:
        counter = float(getattr(env, "common_step_counter", 0))
        w = min(max(counter / float(detector_blend_warmup_steps), 0.0), 1.0)
        out = (1.0 - w) * map_uv + w * live
    else:
        out = live
    if clamp_output:  # match training: its jitter step clamps every corner (incl. the bearing fallback) to [0, 1]
        out = torch.cat([out[..., :2].clamp(0.0, 1.0), out[..., 2:]], dim=-1)
    return output_scale * out.reshape(n, -1)


def _deploy_associated_target(
    env,
    command_name,
    detector,
    rgb,
    map_uv,
    fx,
    fy,
    cx,
    cy,
    width,
    height,
    tilt_deg,
    ratio,
    detector_rate_hz,
    hold_s,
    stats,
    ego_noise_m=0.0,
    ego_noise_tau_s=1.0,
    ego_noise_key="ego",
    snap=False,
    fix_residual_frac=0.3,
    fix_residual_m=0.1,
    ratio_per_s=0.0,
    ratio_max=1.0,
) -> torch.Tensor:
    """The deploy association contract on live detections (see gate_corners_live)."""
    n, device = env.num_envs, map_uv.device
    cmd = env.command_manager.get_term(command_name)
    track = cmd.track

    # -- tick / cache bookkeeping (mirrors _associated_gate_or_map_fallback) ---
    step = env.episode_length_buf
    now = step.to(map_uv.dtype) * env.step_dt
    frame = (
        torch.floor(now * detector_rate_hz).long()
        if detector_rate_hz > 0
        else step.long()
    )
    gate = cmd.next_gate_idx.long()
    cached_uv = getattr(env, "_live_assoc_uv", torch.zeros_like(map_uv))
    cached_time = getattr(
        env,
        "_live_assoc_time",
        torch.full((n,), -torch.inf, device=device, dtype=map_uv.dtype),
    )
    cached_frame = getattr(
        env, "_live_assoc_frame", torch.full((n,), -1, device=device, dtype=torch.long)
    )
    cached_gate = getattr(
        env, "_live_assoc_gate", torch.full((n,), -1, device=device, dtype=torch.long)
    )
    gate_changed = (gate != cached_gate) | (step == 0)
    tick = (frame != cached_frame) | gate_changed
    if hasattr(env, "_live_seen_time") and bool((step == 0).any()):
        env._live_seen_time[step == 0] = -torch.inf
    # age of the last accepted fix of ANY gate (the ego estimate is continuous
    # across gates); the pad is a known pose, so the age restarts at 0 there
    last_fix_any = getattr(
        env, "_live_last_fix_time", torch.zeros(n, device=device, dtype=map_uv.dtype)
    )
    last_fix_any = torch.where(step == 0, torch.zeros_like(last_fix_any), last_fix_any)
    fix_age = (now - last_fix_any).clamp(min=0.0)
    ratio_env = (
        torch.clamp(ratio + ratio_per_s * fix_age, max=ratio_max)
        if ratio_per_s > 0.0
        else torch.full_like(fix_age, ratio)
    )
    tick_idx = torch.nonzero(tick, as_tuple=False).flatten()

    accepted = torch.zeros(n, dtype=torch.bool, device=device)
    det_uv = torch.zeros_like(map_uv)
    if tick_idx.numel() > 0:
        # -- map projection of EVERY gate's inner square, per env (pixels) ------
        pos_w = cmd._gate_center_w(track.data.object_link_pos_w)  # (n, G, 3)
        quat_w = track.data.object_quat_w  # (n, G, 4)
        g = pos_w.shape[1]
        kp = cmd._compute_keypoints_w(pos_w.reshape(-1, 3), quat_w.reshape(-1, 4))[
            :, :4
        ]
        p_b = points_to_body_frame(env, kp.reshape(n, g * 4, 3)).reshape(n, g, 4, 3)
        if ego_noise_m > 0.0:
            # same OU state gate_corners_image advanced this step (once per step per key)
            err = _gate_map_position_error(
                env,
                ego_noise_key,
                n,
                ego_noise_m,
                ego_noise_tau_s,
                p_b.device,
                p_b.dtype,
            )
            p_b = p_b + err.view(n, 1, 1, 3)
        r_bc = body_camera_rotation(tilt_deg).to(device=device, dtype=p_b.dtype)
        p_cam = p_b @ r_bc
        u, v, _vis = pinhole_project(p_cam, fx, fy, cx, cy, width, height)
        proj_px = torch.stack([u, v], dim=-1)  # (n, G, 4, 2)
        in_front = (-p_cam[..., 2]).mean(dim=-1) > 0.01  # (n, G) centre ahead
        ids = torch.arange(g, device=device)
        unpassed = (
            torch.ones(n, g, dtype=torch.bool, device=device)
            if cmd.cfg.loop_track
            else ids.view(1, g) >= gate.view(n, 1)
        )
        valid_gate = in_front & unpassed

        # -- detections on the ticking envs only (30 Hz camera, not 100 Hz) ----
        dets = detector.detect_all(rgb[tick_idx])
        stats["ticks"] += int(tick_idx.numel())
        dmax = max((d.shape[0] for d in dets), default=0)
        if dmax > 0:
            d_pad = torch.zeros(tick_idx.numel(), dmax, 4, 2, device=device)
            d_mask = torch.zeros(
                tick_idx.numel(), dmax, dtype=torch.bool, device=device
            )
            for k, d in enumerate(dets):
                if d.shape[0] > 0:
                    d_pad[k, : d.shape[0]] = d.to(device)
                    d_mask[k, : d.shape[0]] = True
            stats["frames_with_det"] += int(d_mask.any(dim=1).sum())
            proj_t = proj_px[tick_idx]  # (t, G, 4, 2)
            resid = proj_t.unsqueeze(1) - d_pad.unsqueeze(2)  # (t, D, G, 4, 2)
            cost = (resid * resid).sum(dim=(-1, -2))  # (t, D, G) px^2
            edge = (
                (torch.roll(d_pad, -1, dims=2) - d_pad).norm(dim=-1).mean(dim=-1)
            )  # (t, D)
            norm_err = torch.sqrt(cost / 8.0) / edge.clamp(min=1e-6).unsqueeze(-1)
            admissible = (
                (norm_err <= ratio_env[tick_idx].view(-1, 1, 1))
                & d_mask.unsqueeze(-1)
                & valid_gate[tick_idx].unsqueeze(1)
            )
            cost = torch.where(admissible, cost, torch.full_like(cost, float("inf")))
            # global assignment per env (small matrices; only envs with a candidate)
            cand = (
                torch.nonzero(admissible.any(dim=(1, 2)), as_tuple=False)
                .flatten()
                .tolist()
            )
            if cand:
                from scipy.optimize import linear_sum_assignment

                cost_cpu = cost[cand].cpu().numpy()
                gate_cpu = gate[tick_idx[cand]].cpu().numpy()
                seen_uv = getattr(env, "_live_seen_uv", None)
                if seen_uv is None or seen_uv.shape[1] != g:
                    seen_uv = torch.zeros(n, g, 4, 3, device=device)
                    seen_time = torch.full(
                        (n, g), -torch.inf, device=device, dtype=map_uv.dtype
                    )
                else:
                    seen_time = env._live_seen_time
                for kk, k in enumerate(cand):
                    c = cost_cpu[kk]
                    finite = np.isfinite(c)
                    work = np.where(finite, c, 1e12)
                    rows, cols = linear_sum_assignment(work)
                    e = tick_idx[k]
                    for r, col in zip(rows, cols):
                        if not finite[r, col]:
                            continue
                        uvn = torch.stack(
                            [
                                (d_pad[k, r, :, 0] / width).clamp(0.0, 1.0),
                                (d_pad[k, r, :, 1] / height).clamp(0.0, 1.0),
                                torch.ones(4, device=device),
                            ],
                            dim=-1,
                        )
                        # every admissible assignment is a sighting of THAT gate: remember it
                        seen_uv[e, col] = uvn
                        seen_time[e, col] = now[e]
                        if col == gate_cpu[kk]:
                            accepted[e] = True
                            det_uv[e] = uvn
                env._live_seen_uv = seen_uv
                env._live_seen_time = seen_time
            stats["associated"] += int(accepted.sum())

    if snap and bool(accepted.any()):
        _snap_kf_ego_error(
            env, ego_noise_key, accepted, fix_residual_frac, fix_residual_m
        )

    env._live_last_fix_time = torch.where(accepted, now, last_fix_any)
    cached_uv = torch.where(accepted.view(n, 1, 1), det_uv, cached_uv)
    cached_time = torch.where(accepted, now, cached_time)
    cached_time = torch.where(
        gate_changed & ~accepted, torch.full_like(cached_time, -torch.inf), cached_time
    )
    cached_frame = torch.where(tick, frame, cached_frame)
    use_det = (now - cached_time) <= hold_s
    stats["used_det"] += int(use_det.sum())
    env._live_assoc_uv = cached_uv
    env._live_assoc_time = cached_time
    env._live_assoc_frame = cached_frame
    env._live_assoc_gate = gate
    return torch.where(use_det.view(n, 1, 1), cached_uv, map_uv)


def _publish_kf_ego_error(env, key, err_w: torch.Tensor) -> None:
    """Expose the WORLD-frame error as the body-frame offset the OU slot expects.

    VIO error is fixed in the world, not in the airframe: the same 0.4 m of
    accumulated drift must stay put while the drone banks and pitches, so the
    body-frame offset :func:`gate_corners_image` adds is re-derived from the
    world error at the current attitude every step.
    """
    robot = env.scene["robot"]
    err_b = math_utils.quat_apply(math_utils.quat_inv(robot.data.root_quat_w), err_w)
    setattr(env, f"_gate_map_error_{key}", err_b)
    setattr(env, f"_gate_map_error_step_{key}", env.episode_length_buf.clone())


def _advance_kf_ego_error(env, key, n, vel_sigma, vel_tau, vel_bound, device) -> None:
    """One step of the VIO+KF ego-position error (world frame); published on the key.

    Velocity error: AR(1) (stationary sigma ``vel_sigma`` per axis, time
    constant ``vel_tau``, clamped to ``vel_bound``); position error integrates
    it. Zero on the pad. Published through :func:`_publish_kf_ego_error` with
    this step's stamp so :func:`gate_corners_image` (this term's fallback and
    the look-ahead term, both with ``ego_noise_key=key``) consume it instead of
    advancing their own process. ``vel_sigma = 0`` publishes a zero error.
    """
    step = env.episode_length_buf
    err = getattr(env, f"_live_kf_err_{key}", None)
    if err is None or err.shape[0] != n:
        err = torch.zeros(n, 3, device=device)
        verr = torch.zeros(n, 3, device=device)
    else:
        verr = getattr(env, f"_live_kf_verr_{key}")
    stamped = getattr(env, f"_live_kf_step_{key}", None)
    if stamped is not None and bool((stamped == step).all()):
        return  # already advanced this step (a second term asked)
    if vel_sigma > 0.0:
        dt = float(env.step_dt)
        a = math.exp(-dt / max(vel_tau, 1e-3))
        verr = a * verr + math.sqrt(
            max(1.0 - a * a, 0.0)
        ) * vel_sigma * torch.randn_like(verr)
        verr = verr.clamp(-vel_bound, vel_bound)
        err = err + verr * dt
    else:
        err = torch.zeros_like(err)
        verr = torch.zeros_like(verr)
    just_reset = (step == 0).unsqueeze(-1)
    err = torch.where(just_reset, torch.zeros_like(err), err)
    verr = torch.where(just_reset, torch.zeros_like(verr), verr)
    setattr(env, f"_live_kf_err_{key}", err)
    setattr(env, f"_live_kf_verr_{key}", verr)
    setattr(env, f"_live_kf_step_{key}", step.clone())
    _publish_kf_ego_error(env, key, err)
    # telemetry: how big is the error the policy is actually flying against
    st = getattr(env, "_live_stats", None)
    if st is not None:
        mag = err.norm(dim=-1)
        st["err_abs_sum"] = st.get("err_abs_sum", 0.0) + float(mag.sum())
        st["err_steps"] = st.get("err_steps", 0) + n
        st["err_gt_0p3"] = st.get("err_gt_0p3", 0) + int((mag > 0.3).sum())


def _snap_kf_ego_error(
    env, key, accepted, residual_frac, residual_m, vel_frac=0.5
) -> None:
    """The KF measurement update: an associated detection collapses the error.

    Position error -> ``residual_frac`` of itself + ``residual_m`` of fresh
    noise (the fix's own PnP error); velocity error is halved (the flown
    filter corrects it by at most ~0.35 m/s on a fix, handoff sec. 8).
    """
    err = getattr(env, f"_live_kf_err_{key}")
    verr = getattr(env, f"_live_kf_verr_{key}")
    st = getattr(env, "_live_stats", None)
    if st is not None:
        mag = err.norm(dim=-1)[accepted]
        st["fix_err_abs_sum"] = st.get("fix_err_abs_sum", 0.0) + float(mag.sum())
        st["fixes"] = st.get("fixes", 0) + int(accepted.sum())
    snapped = residual_frac * err + residual_m * torch.randn_like(err)
    err = torch.where(accepted.unsqueeze(-1), snapped, err)
    verr = torch.where(accepted.unsqueeze(-1), vel_frac * verr, verr)
    setattr(env, f"_live_kf_err_{key}", err)
    setattr(env, f"_live_kf_verr_{key}", verr)
    _publish_kf_ego_error(env, key, err)


def last_fix_corners(
    env,
    command_name: str = "target",
    max_age_s: float = 3.0,
) -> torch.Tensor:
    """The last ASSOCIATED detection of the current target gate, and its age.

    Richik's Idea 1 in the form the flown stack can actually provide: the
    association module knows which detection it last accepted for the target
    and when. This term appends that memory to the observation --
    ``[u0, v0, vis0, ..., u3, v3, vis3, age]`` (13-D): the accepted corners as
    they appeared at the fix (normalised, Isaac order) and the time since the
    fix in seconds, clamped to ``max_age_s`` and scaled to ``[0, 1]``. With no
    fix yet for this gate (episode start, or the target just changed) the
    corners are zero and the age is 1. Reads the cache
    :func:`gate_corners_live` maintains in deploy-association mode, so it must
    sit AFTER ``gate_uv`` in the observation group. A feed-forward policy fed
    the current (map-placed, drifting) corners AND the last true sighting plus
    its age can learn to dead-reckon across the coast; the map drifts, the
    fix does not.
    """
    n, device = env.num_envs, env.device
    uv = getattr(env, "_live_assoc_uv", None)
    t_fix = getattr(env, "_live_assoc_time", None)
    out = torch.zeros(n, 13, device=device)
    out[:, 12] = 1.0
    if uv is None or t_fix is None:
        return out
    now = env.episode_length_buf.to(uv.dtype) * env.step_dt
    has_fix = torch.isfinite(t_fix)
    age = ((now - t_fix) / max_age_s).clamp(0.0, 1.0)
    out[:, :12] = torch.where(
        has_fix.view(n, 1), uv.reshape(n, 12), torch.zeros(n, 12, device=device)
    )
    out[:, 12] = torch.where(has_fix, age, torch.ones_like(age))
    return out


def future_gates_seen(
    env,
    command_name: str = "target",
    n_future: int = 2,
    max_age_s: float = 3.0,
) -> torch.Tensor:
    """What perception has SEEN of the gates after the target, and how long ago.

    The deploy association assigns every admissible detection to an unpassed
    gate, not only the target; those assignments are sightings of future
    gates the flown stack already computes and then discards. This term keeps
    them: for each of the next ``n_future`` gates after the target, the corners
    of the last accepted detection of that gate (normalised, Isaac order, as
    seen at the sighting) and the age of that sighting (0..``max_age_s`` s →
    [0, 1]; zeros / age 1 when never seen this episode). ``n_future * 13``
    dims, appended after the target/last-fix channels. Depends on
    :func:`gate_corners_live` in deploy-association mode running earlier in
    the observation group.
    """
    n, device = env.num_envs, env.device
    out = torch.zeros(n, n_future * 13, device=device)
    out[:, 12::13] = 1.0
    seen_uv = getattr(env, "_live_seen_uv", None)
    seen_time = getattr(env, "_live_seen_time", None)
    if seen_uv is None or seen_time is None:
        return out
    g = seen_uv.shape[1]
    gi = env.command_manager.get_term(command_name).next_gate_idx.long()
    now = env.episode_length_buf.to(seen_time.dtype) * env.step_dt
    rows = torch.arange(n, device=device)
    for j in range(1, n_future + 1):
        idx = (gi + j).clamp(max=g - 1)
        valid = (gi + j <= g - 1) & torch.isfinite(seen_time[rows, idx])
        uv = seen_uv[rows, idx].reshape(n, 12)
        age = ((now - seen_time[rows, idx]) / max_age_s).clamp(0.0, 1.0)
        base = (j - 1) * 13
        out[:, base : base + 12] = torch.where(
            valid.view(n, 1), uv, torch.zeros_like(uv)
        )
        out[:, base + 12] = torch.where(valid, age, torch.ones_like(age))
    return out


def gate_corners_image_annealed(
    env,
    command_name: str,
    gate_attr: str,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    tilt_deg: float,
    bearing_mrad,
    range_frac,
    far_range_m: float,
    dropout_target: float = 0.4,
    dropout_warmup_steps: int = 90000,
    corner_jitter_px: float = 0.0,
    corner_dropout: float = 0.0,  # accepted (comes from DETECTOR) but overridden by the anneal
    detection_dropout: float = 0.0,  # accepted but overridden by the anneal
    corner_swap: float = 0.0,
    ego_noise_m: float = 0.0,
    ego_noise_tau_s: float = 1.0,
    coordinate_limit: float = 1.0,
    angular_fallback_blend: float = 0.0,
    output_scale: float = 1.0,
) -> torch.Tensor:
    """gate_corners_image with detection/corner dropout annealed 0 -> target.

    ``env.common_step_counter`` increments by 1 per policy step (128/iteration at
    ``num_steps_per_env=128``), so a warmup of ~90k spans ~700 iterations. A
    warmup of 0 applies the full target immediately (use at evaluation). The
    warm-started policy therefore starts on the clean corners it flies today and
    is weaned onto the persistent relative-pose channel as the corners degrade.
    """
    counter = float(getattr(env, "common_step_counter", 0))
    if dropout_warmup_steps > 0:
        w = min(max(counter / float(dropout_warmup_steps), 0.0), 1.0)
    else:
        w = 1.0
    det_drop = w * dropout_target
    corn_drop = w * dropout_target * 0.4
    return gate_corners_image(
        env,
        command_name,
        gate_attr,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        width=width,
        height=height,
        tilt_deg=tilt_deg,
        bearing_mrad=bearing_mrad,
        range_frac=range_frac,
        far_range_m=far_range_m,
        corner_jitter_px=corner_jitter_px,
        corner_dropout=corn_drop,
        detection_dropout=det_drop,
        corner_swap=corner_swap,
        ego_noise_m=ego_noise_m,
        ego_noise_tau_s=ego_noise_tau_s,
        output_scale=output_scale,
        coordinate_limit=coordinate_limit,
        angular_fallback_blend=angular_fallback_blend,
    )


__all__ = [
    "future_gates_seen",
    "gate_corners_image_annealed",
    "gate_corners_live",
    "last_fix_corners",
]
