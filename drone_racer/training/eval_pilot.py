#!/usr/bin/env python3
"""Learning-free pilot on a known track: plan a slow path through every gate, track it, score it from the pad.

No policy and no training. The pilot knows the gate map and the start pose; it plans a smooth path through
each gate's approach -> centre -> exit points (a stop-climb-turn at a stacked double gate), rides a slow speed
profile along it, and tracks it with a geometric controller that outputs the same collective-thrust + body-rate
command the policies use (the plant's thrust curve and rate limits are read from the live action term, so the
same pilot runs on the 85c or competition plant and under randomisation). The environment's own gate credit,
collision, floor and stall terminations score it, exactly as eval_pad_start scores a policy.

The thrust model is never trusted on its own. A disturbance observer compares the acceleration the airframe
actually shows (an accelerometer measures it on the drone) with what the last commands should have produced
through a first-order motor lag, low-passes the difference and cancels it. That absorbs a wrong mass or thrust
curve, the random rotor state the pad start resets into, drag and wind; without it the nominal controller carried
a 0.4-0.7 m altitude error into the first gate and struck its top bar. The pilot also hovers at the start point
for --hold_s before it follows the path, so the reset transient settles first.

State the pilot uses: true attitude and specific force (the IMU provides them well) and position/velocity that are
exact by default or drift like a visual-inertial estimate (--pos_noise_m, --vel_noise_mps), optionally corrected by
gate fixes close to a gate that is ahead (--fix_radius_m), the way a detector + PnP update would.

Usage::

    Q3_TRACK_YAML=aigp_physical_2lap_v7real.yaml python drone_racer/training/eval_pilot.py --task Isaac-Drone-Racer-Q3Phys-Play-v1 \
        --num_envs 128 --json_out pilot.json --failure_map pilot.map.json
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

from drone_racer.utils.launcher_cli import add_isaac_launcher_args

parser = argparse.ArgumentParser(description="Learning-free known-track pilot, scored from the pad.")
parser.add_argument("--task", default="Isaac-Drone-Racer-Q3Phys-Play-v1")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--episode_s", type=float, default=240.0)
parser.add_argument("--stall_s", type=float, default=12.0,
                    help="no-progress window of the stall termination (env default 4 s); 0 keeps the env's")
parser.add_argument("--cruise", type=float, default=2.0, help="cruise speed along the path (m/s)")
parser.add_argument("--gate_speed", type=float, default=1.2, help="speed within 1 m of a gate centre")
parser.add_argument("--turn_speed", type=float, default=0.7, help="speed at a stacked-gate turnaround")
parser.add_argument("--approach_m", type=float, default=1.6, help="approach/exit distance along a real gate's normal")
parser.add_argument("--frame_half_m", type=float, default=1.35, help="outer half-size of a real gate frame")
parser.add_argument("--frame_margin_m", type=float, default=0.9, help="clearance kept from a frame the path is not passing through")
parser.add_argument("--detour_clear_m", type=float, default=2.0, help="gap kept between a detour and the frame it goes round")
parser.add_argument("--leg_alt_m", type=float, default=1.9, help="minimum path height away from gates (more floor margin under drift); 0 = off")
parser.add_argument("--acc", type=float, default=1.5, help="longitudinal acceleration limit (m/s^2)")
parser.add_argument("--acc_lat", type=float, default=2.0, help="lateral acceleration limit for the speed profile")
parser.add_argument("--kp", type=float, default=6.0)
parser.add_argument("--kd", type=float, default=4.5)
parser.add_argument("--ki_z", type=float, default=0.0, help="altitude integrator (the disturbance observer already removes offsets)")
parser.add_argument("--k_att", type=float, default=7.0, help="tilt loop gain (rad/s per rad)")
parser.add_argument("--k_yaw", type=float, default=1.5, help="heading loop gain (rad/s per rad), separate from tilt")
parser.add_argument("--max_tilt_deg", type=float, default=35.0)
parser.add_argument("--lead", type=int, default=6, help="path samples (5 cm each) the position reference leads the progress point")
parser.add_argument("--hold_s", type=float, default=0.6, help="hover at the start point this long before following the path")
parser.add_argument("--dob_tau_s", type=float, default=0.25, help="disturbance-observer time constant; 0 disables it")
parser.add_argument("--dob_max", type=float, default=5.0, help="bound on each axis of the cancelled disturbance (m/s^2)")
parser.add_argument("--motor_tau_s", type=float, default=0.15, help="motor lag the observer's thrust model assumes")
parser.add_argument("--max_yaw_rate", type=float, default=0.8, help="yaw-rate command limit (rad/s); yaw torque costs the rotors most")
parser.add_argument("--no_premix", action="store_true", help="skip shrinking torque requests that would clamp a rotor")
parser.add_argument("--ctrl_hz", type=float, default=100.0,
                    help="flight-computer update rate: commands are held and state (incl. IMU) is sampled only at this rate")
parser.add_argument("--state_delay_ms", type=float, default=0.0, help="age of the state the flight computer acts on")
parser.add_argument("--pos_noise_m", type=float, default=0.0, help="stationary sigma of a drifting position error")
parser.add_argument("--pos_noise_z_m", type=float, default=-1.0, help="vertical sigma of that error (<0: same as --pos_noise_m)")
parser.add_argument("--noise_tau_s", type=float, default=4.0)
parser.add_argument("--vel_noise_mps", type=float, default=0.0)
parser.add_argument("--fix_radius_m", type=float, default=0.0, help=">0: gate fixes within this range of a gate ahead")
parser.add_argument("--fix_residual_m", type=float, default=0.10)
parser.add_argument("--fix_gain", type=float, default=0.7,
                    help="share of the estimate error a gate fix removes (each fix keeps 1-gain and adds a residual draw)")
parser.add_argument("--fix_filter", action="store_true",
                    help="blend fixes like a filter: each fix keeps 1-gain of the error and adds gain x a residual draw, so repeated\n                         detections average their noise (off: every fix adds a full residual draw)")
parser.add_argument("--fix_error_table", default="",
                    help="replay measured detector errors from a PnP probe raw capture (<probe>_raw.npz) at every gate fix")
parser.add_argument("--fix_error_solver", default="ippe", choices=["ippe", "sqpnp"], help="which solver's recorded error to replay")
parser.add_argument("--fix_detect_json", default="", help="probe JSON whose per-range detection rate drops fixes")
parser.add_argument("--fix_innovation_gate_m", type=float, default=0.0,
                    help=">0: reject a fix whose implied correction differs from the current estimate error by more than this")
parser.add_argument("--live_fixes", action="store_true",
                    help="position fixes from the deployed perception in the loop (YOLO on the rendered frame, association by\n                         projection from the drifting estimate, PnP); needs a camera task and --enable_cameras")
parser.add_argument("--live_fix_solver", default="ippe", choices=["ippe", "sqpnp"])
parser.add_argument("--live_fix_gates", type=int, default=3, help="associate detections with this many upcoming map gates")
parser.add_argument("--live_fix_ratio", type=float, default=0.35, help="deployed association gate: RMS corner px / mean edge px")
parser.add_argument("--live_fix_ratio_grow", type=float, default=0.0,
                    help="widen the association gate by this much per second without a fix (after --live_fix_ratio_delay_s),\n                         up to --live_fix_ratio_max. The score is about (position error / 1.5 m), so the fixed 0.35 locks a\n                         drone whose estimate drifted past ~0.5 m out of every fix (contestant G6: 0.8 m, zero fixes on the\n                         final approach, frame strike); 0 = fixed gate")
parser.add_argument("--live_fix_ratio_delay_s", type=float, default=2.0)
parser.add_argument("--live_fix_ratio_max", type=float, default=0.9)
parser.add_argument("--live_fix_range_m", type=float, default=6.0, help="use detections of gates within this estimated range")
parser.add_argument("--live_fix_quality", action="store_true",
                    help="only use detections of a gate at least --live_fix_ahead_m ahead of the drone along its fly-through axis, at\n                         >= --live_fix_min_range_m, with all corners --live_fix_edge_px inside the image and PnP reprojection\n                         <= --live_fix_max_reproj_px")
parser.add_argument("--live_fix_ahead_m", type=float, default=1.0)
parser.add_argument("--live_fix_min_range_m", type=float, default=1.5)
parser.add_argument("--live_fix_edge_px", type=float, default=10.0)
parser.add_argument("--live_fix_max_reproj_px", type=float, default=3.0)
parser.add_argument("--live_fix_soft_reproj_px", type=float, default=0.0,
                    help="keep detections with PnP reprojection between --live_fix_max_reproj_px and this, at fix gain scaled by\n                         max_reproj / reproj (contestant G8: quads distorted to 13-16 px still locate the drone to\n                         0.13-0.15 m median); 0 = off")
parser.add_argument("--drift_model", choices=["ou", "vio"], default="ou",
                    help="ou: position and velocity errors are separate OU processes (--pos_noise_m, --noise_tau_s); vio: the\n                         measured VIO+KF error of the deploy handoff (sec. 8), velocity error AR(1) (--vel_noise_mps,\n                         --vio_vel_tau_s, bounded) integrated into the horizontal position error (capped), altitude kept\n                         as its own OU process (--pos_noise_z_m); a gate fix halves the velocity error")
parser.add_argument("--vio_vel_tau_s", type=float, default=1.5)
parser.add_argument("--vio_vel_bound_mps", type=float, default=0.9)
parser.add_argument("--vio_pos_cap_m", type=float, default=2.5)
parser.add_argument("--vio_fix_vel_frac", type=float, default=0.5, help="velocity error kept at a gate fix (vio drift)")
parser.add_argument("--fix_view_cone", action="store_true",
                    help="synthetic / replayed fixes only while all four inner corners of the target gate are inside the FPV\n                         image (AIGP_CAMERA intrinsics and tilt, --fix_view_margin_px): the real detector cannot see a gate out of view")
parser.add_argument("--fix_view_margin_px", type=float, default=10.0)
parser.add_argument("--fix_view_gates", type=int, default=1,
                    help="with --fix_view_cone: a synthetic fix is available while ANY of the target and the next N-1 gates\n                         is in view, ahead and in range (the detector sees gates other than the target)")
parser.add_argument("--gaze_m", type=float, default=0.0,
                    help="within this distance of the target gate, point the heading (and so the FPV camera) at the gate\n                         centre instead of along the path; 0 = off. A gate out of view gives the estimator no fix")
parser.add_argument("--gaze_normal_m", type=float, default=2.0,
                    help="closer than this (horizontally) to the target gate, head along its fly-through normal")
parser.add_argument("--fix_only_gates", type=str, default="",
                    help="comma-separated gate indices: synthetic / replayed fixes only while one of these is the target\n                         (e.g. stand in for a detector that handles the stacked gate, next to --live_fixes elsewhere)")
parser.add_argument("--att_noise_deg", type=float, default=0.0,
                    help="attitude error the controller sees: AR(1) small rotation, stationary sigma per axis (deg); the deploy\n                         handoff measured 0.6 deg, bound 1.7 deg")
parser.add_argument("--att_noise_bound_deg", type=float, default=1.7)
parser.add_argument("--att_noise_tau_s", type=float, default=1.0)
parser.add_argument("--level_approach_m", type=float, default=0.0,
                    help="add a waypoint this far before each real gate, at gate height, so a climb or descent from the previous\n                         gate ends before the final approach and the gate stays in the FPV view (G1 after G0-upper); 0 = off")
parser.add_argument("--level_turn_m", type=float, default=0.0,
                    help="lengthen a gate's level approach by this much per 90 deg the path must turn onto the gate's normal\n                         (beyond 30 deg), so the heading settles with the gate in view before the fix window (G6 on the\n                         contestant track is flown back past itself: a 3 m approach never showed it); 0 = off")
parser.add_argument("--level_climb_k", type=float, default=0.0,
                    help="lengthen a gate's level approach by this many metres per metre of height change from the previous\n                         waypoint (a climbing approach holds a high gate above the image)")
parser.add_argument("--level_max_m", type=float, default=6.0, help="cap on the lengthened level approach")
parser.add_argument("--turn_out_m", type=float, default=0.0,
                    help="stacked-gate turnaround this far past the upper opening (0 = approach_m + 0.9)")
parser.add_argument("--turn_z_frac", type=float, default=0.5,
                    help="turnaround height from the upper (0) to the lower (1) opening's centre; 1 = level with the lower\n                         opening, so it is in view once the heading has come round")
parser.add_argument("--yaw_wait", type=str, default="",
                    help="a0,a1,smin: while gazing at a gate within --yaw_wait_range_m, scale path progress (reference lead,\n                         speed and feed-forward) from 1 at a0 deg of heading error down to smin at a1, so the camera comes\n                         round before the drone arrives; empty = off")
parser.add_argument("--yaw_wait_range_m", type=float, default=7.0)
parser.add_argument("--rate_observer_tau_s", type=float, default=0.0,
                    help="rotor premix on an observed body rate: predicted from the rates already commanded (first-order rate\n                         loop) and pulled toward the gyro with this time constant; 0 = the raw gyro. The raw gyro re-injects\n                         its noise into the rate command whenever the premix shrinks yaw (0.05 rad/s -> rotors clamped, climb)")
parser.add_argument("--acc_noise_mps2", type=float, default=0.0, help="white noise on the measured acceleration the disturbance observer uses")
parser.add_argument("--gyro_noise_rps", type=float, default=0.0, help="white noise on the body rates the controller sees (rad/s)")
parser.add_argument("--fix_min_range_m", type=float, default=0.0,
                    help="synthetic / replayed gate fixes only when the target gate is at least this far (the real detector\n                         stops firing once the gate overfills the view)")
parser.add_argument("--live_fix_lag_steps", type=int, default=0,
                    help="solve each frame against the attitude and position from this many simulation steps earlier")
parser.add_argument("--live_fix_exclude_gates", type=str, default="",
                    help="comma-separated gate indices never used for live fixes (e.g. the stacked G0 pair, whose lower\n                         gate the detector merges with the gate on top of it)")
parser.add_argument("--live_detector", choices=["yolo", "gatenet"], default="yolo",
                    help="live fixes from the deployed YOLO-pose detector, or from GateNet frame masks (opening corners)")
parser.add_argument("--gatenet_model", type=str, default="checkpoints/local/gatenet.onnx")
parser.add_argument("--gatenet_thresh", type=float, default=0.5)
parser.add_argument("--video_out", type=str, default="", help="write an MP4 of --video_env: chase view (with --video_chase) over\n                    the FPV frame with the live detections drawn")
parser.add_argument("--video_env", type=int, default=0)
parser.add_argument("--video_every", type=int, default=2, help="record every N-th simulation step")
parser.add_argument("--video_chase", action="store_true", help="add a third-person chase camera behind the drone")
parser.add_argument("--video_caption", type=str, default="")
parser.add_argument("--dump_yolo_dataset", type=str, default="",
                    help="write full-resolution FPV frames with YOLO-pose gate labels (every gate in view) to this directory")
parser.add_argument("--dump_yolo_hz", type=float, default=5.0)
parser.add_argument("--dump_yolo_max", type=int, default=5000)
parser.add_argument("--dump_yolo_keep_plain", type=float, default=0.3, help="keep fraction of frames without a stacked gate")
parser.add_argument("--dump_yolo_stacked", type=str, default="1,2,12,13,23", help="gate indices always kept when in view")
parser.add_argument("--dump_yolo_tag", type=str, default="run")
parser.add_argument("--live_fix_dump", type=str, default="",
                    help="write every associated detection (features, PnP and true camera-frame vectors, fix error at\n                         pose lags 0-3 steps) to this .npz")
parser.add_argument("--live_fix_oracle_assoc", action="store_true",
                    help="diagnostic: associate detections by projecting the gates from the TRUE position (PnP still measures)")
parser.add_argument("--max_speed", type=float, default=0.0,
                    help=">0: above this estimated speed, drop the part of the command that would speed the drone up further")
parser.add_argument("--json_out", default="")
parser.add_argument("--failure_map", default="")
parser.add_argument("--trajectory_out", default="")
parser.add_argument("--bc_dump", default="",
                    help="npz for behaviour cloning: every live drone's policy and critic observations (noise-free) and the\n                         raw action the pilot sent, every --bc_every env steps")
parser.add_argument("--bc_every", type=int, default=2)
parser.add_argument("--bc_action_noise", type=float, default=0.0,
                    help="DART: fly the pilot's action plus Gaussian noise (per-drone std drawn uniformly in [0, this]) while the\n                         dump keeps the clean action as the label, so the clone sees how the pilot recovers; 0 = off")
parser.add_argument("--bc_noise_tau_s", type=float, default=0.3, help="correlation time of the DART action noise")
parser.add_argument("--policy_ckpt", default="",
                    help="DAgger: fly this rsl_rl actor (policy observation -> action); the pilot still computes its own action\n                         every step, which is what --bc_dump records")
parser.add_argument("--dagger_beta", type=float, default=0.0,
                    help="with --policy_ckpt: per control tick, the probability that the pilot's action is flown instead")
parser.add_argument("--obs_ang_blend", type=float, default=-1.0,
                    help="set the policy gate_uv / next_gate_uv angular_fallback_blend (the Q3 training runs use 1.0); <0 = task default")
parser.add_argument("--est_log", default="", help="npz: every drone's true position, estimate error, target and path progress at 10 Hz")
parser.add_argument("--dump_gpn_dataset", default="",
                    help="record GatePoseNet training data (320x192 RGB + true ego + gate labels, 30 Hz) here; needs a camera task")
parser.add_argument("--dump_max_samples", type=int, default=20000)
parser.add_argument("--pnp_probe", default="",
                    help="score the deployed YOLO detector + PnP against simulator truth while flying (JSON path); needs a camera task")
parser.add_argument("--pnp_probe_hz", type=float, default=10.0)
add_isaac_launcher_args(parser)
args, _ = parser.parse_known_args(["--headless"] + sys.argv[1:])
app = AppLauncher(args).app

import collections
import json
import math
import os

import gymnasium as gym
import isaaclab.utils.math as mu
import isaaclab_tasks  # noqa: F401
import numpy as np
import torch
from isaaclab_tasks.utils import parse_env_cfg

import drone_racer  # noqa: F401

G = 9.81


def catmull_rom(pts: np.ndarray, spacing: float = 0.05) -> np.ndarray:
    """Centripetal Catmull-Rom through pts (N,3), densely resampled at ~spacing; also each point's path index."""
    P = np.vstack([pts[0] - (pts[1] - pts[0]), pts, pts[-1] + (pts[-1] - pts[-2])])
    out, at = [], []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        def tj(ti, a, b):
            return ti + max(np.linalg.norm(b - a), 1e-6) ** 0.5
        t0 = 0.0; t1 = tj(t0, p0, p1); t2 = tj(t1, p1, p2); t3 = tj(t2, p2, p3)
        n = max(2, int(np.linalg.norm(p2 - p1) / spacing))
        at.append(len(out))
        for t in np.linspace(t1, t2, n, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    at.append(len(out))
    out.append(pts[-1])
    return np.asarray(out), np.asarray(at)


class LiveGateFixes:
    """Position fixes from the deployed perception on the rendered FPV frames, in the loop.

    At every detector tick (30 Hz) for each flying drone: run the YOLO gate detector on the frame, project the inner
    corners of the next ``n_gates`` map gates from the drone's own drifting position estimate and its attitude, and
    associate detections the way the deployed stack does (RMS corner distance over the mean detected edge <= ``ratio``).
    Each associated detection is solved with PnP on the 1.5 m inner square for the gate centre in the camera frame; the
    gate's map centre minus that vector (rotated through the attitude) minus the camera mount offset measures the drone
    position, and the measurements of one frame are averaged. The true position is only used to log the fix error.
    """

    def __init__(self, env, cmd, model_path, n_envs, device, solver="ippe", n_gates=3, ratio=0.35, max_range_m=6.0,
                 tick_hz=30.0, oracle_assoc=False, quality=False, ahead_m=1.0, min_range_m=1.5, edge_px=10.0,
                 max_reproj_px=3.0, lag_steps=0, exclude_gates=(), detector=None, soft_reproj_px=0.0,
                 ratio_grow=0.0, ratio_delay_s=2.0, ratio_max=0.9):
        import cv2

        from drone_racer.assets.cameras import AIGP_CAMERA
        from drone_racer.perception.gpn import canonical_tltrbrbl
        from drone_racer.perception.live_detector import LiveDetectorConfig, LiveGateDetector
        from drone_racer.utils.gate_keypoint_projector import body_camera_rotation

        self.cv2, self.canon = cv2, canonical_tltrbrbl
        self.env, self.cmd, self.dev, self.cam = env, cmd, device, AIGP_CAMERA
        c = AIGP_CAMERA
        self.K = np.array([[c.fx, 0.0, c.cx], [0.0, c.fy, c.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        h = 0.75
        self.obj = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float64)
        self.r_bc = body_camera_rotation(c.tilt_deg).to(device).float()
        self.cam_off_b = torch.tensor([0.1, 0.0, 0.03], device=device)      # TiledCameraCfg offset on the body
        self.detector = detector if detector is not None else LiveGateDetector(LiveDetectorConfig(model_path=model_path), device=device)
        self.flag = cv2.SOLVEPNP_SQPNP if solver == "sqpnp" else cv2.SOLVEPNP_IPPE_SQUARE
        self.n_gates, self.ratio, self.max_range, self.tick_hz = n_gates, ratio, max_range_m, tick_hz
        self.oracle_assoc = oracle_assoc
        self.quality, self.ahead_m, self.min_range, self.edge_px, self.max_reproj = quality, ahead_m, min_range_m, edge_px, max_reproj_px
        self.soft_reproj = soft_reproj_px
        self.ratio_grow, self.ratio_delay, self.ratio_max = ratio_grow, ratio_delay_s, ratio_max
        self.last_fix_t = torch.zeros(n_envs, device=device)   # episode time of each drone's latest fix
        self.weight = torch.ones(n_envs, device=device)       # per-env weight of the latest fix (soft reprojection gate)
        self.last_frame = torch.full((n_envs,), -1, dtype=torch.long, device=device)
        self.stats = {"ticks": 0, "detections": 0, "associated": 0, "fixes": 0, "gated": 0,
                      "rejected_geometry": 0, "rejected_edge": 0, "rejected_reproj": 0}
        self.err_log = []
        # per target gate: camera frames, frames with the target inside the fix window (range / ahead / in front),
        # of those with all four projected corners inside the image, detections, frames that produced a fix, and the
        # rejection counts. Tells a detector miss apart from a gate that never enters the window.
        self.gate_cols = ("frames", "window", "window_in_img", "win_img_fixed", "dets", "edge", "far", "close", "behind",
                          "score", "assoc", "reproj", "fixed")
        self.gate_stats = collections.defaultdict(lambda: np.zeros(len(self.gate_cols), np.int64))
        self.gate_scores = collections.defaultdict(list)
        self.keep_dets, self.last_dets = False, {}      # video overlay: env -> (detections px, accepted ids, target projection)
        self.r_bc_np, self.off_np = self.r_bc.cpu().numpy().astype(np.float64), self.cam_off_b.cpu().numpy().astype(np.float64)
        self.lag_steps, self.dump = int(lag_steps), False
        self.exclude = set(int(g) for g in exclude_gates)
        self.buf = collections.deque(maxlen=max(4, self.lag_steps + 1))     # (p_true, estimate, attitude) of recent steps
        self.ref_true = None
        self.rows = {k: [] for k in ("env", "t", "k", "gate", "score", "margin", "edge", "reproj", "range", "omega", "speed",
                                     "tvec", "tvec_true", "err_lag", "corners", "kp_world", "R_wb", "cam_true")}
        self.frames = {k: [] for k in ("env", "t", "n", "err")}
        print(f"[pilot] live fixes: {type(self.detector).__name__}, {solver}, {n_gates} gates, ratio {ratio}, range {max_range_m} m, fx {c.fx:.1f}", flush=True)

    @torch.no_grad()
    def measure(self, live, pe, quat, p_true):
        env, cmd, dev = self.env, self.cmd, self.dev
        n = live.shape[0]
        meas = torch.zeros(n, 3, device=dev)
        got = torch.zeros(n, dtype=torch.bool, device=dev)
        self.weight = torch.ones(n, device=dev)
        self.buf.append((p_true.clone(), pe.clone(), quat.clone()))
        # solve each frame against the state lag_steps simulation steps back; the fix then measures that state's error
        p_ref, pe_ref, q_ref = self.buf[max(0, len(self.buf) - 1 - self.lag_steps)]
        self.ref_true = p_ref
        step = env.episode_length_buf
        frame = torch.floor(step.float() * env.step_dt * self.tick_hz).long()
        tick = ((frame != self.last_frame) | (step == 0)) & live
        self.last_frame = torch.where(tick, frame, self.last_frame)
        idx = torch.nonzero(tick, as_tuple=False).flatten()
        if idx.numel() == 0:
            return meas, got
        t = idx.numel()
        self.stats["ticks"] += t
        t_ep = step.float() * env.step_dt
        self.last_fix_t = torch.where(step == 0, torch.zeros_like(self.last_fix_t), self.last_fix_t)
        since_np = (t_ep[idx] - self.last_fix_t[idx]).clamp(min=0.0).cpu().numpy()
        dets = self.detector.detect_all(env.scene["fpv"].data.output["rgb"][idx, ..., :3])
        org = env.scene.env_origins[idx]
        gidx = (cmd.next_gate_idx[idx].long().unsqueeze(1) + torch.arange(self.n_gates, device=dev)).clamp(max=cmd.num_gates - 1)
        link = cmd.track.data.object_link_pos_w[idx.unsqueeze(1), gidx]
        gq = cmd.track.data.object_quat_w[idx.unsqueeze(1), gidx]
        centre = cmd._gate_center_w(link)                                                        # (t, g, 3) world
        kp = cmd._compute_keypoints_w(centre.reshape(-1, 3), gq.reshape(-1, 4)).reshape(t, self.n_gates, 8, 3)[:, :, :4]
        R_wb = mu.matrix_from_quat(q_ref[idx])
        base = p_ref[idx] if self.oracle_assoc else pe_ref[idx]
        cam_est = base + org + (R_wb @ self.cam_off_b.view(3, 1)).squeeze(-1)                   # camera the projection uses
        p_b = torch.einsum("tji,tgkj->tgki", R_wb, kp - cam_est.view(t, 1, 1, 3))
        p_gl = p_b @ self.r_bc
        depth = -p_gl[..., 2]
        dd = depth.clamp(min=0.05)
        uv = torch.stack([self.cam.fx * p_gl[..., 0] / dd + self.cam.cx, self.cam.cy - self.cam.fy * p_gl[..., 1] / dd], -1)
        front = (depth.min(dim=-1).values > 0.3).cpu().numpy()
        rng_est = (centre - cam_est.view(t, 1, 3)).norm(dim=-1).cpu().numpy()
        # how far the drone still is before each gate's plane, along its fly-through axis (from the estimate)
        n_w = mu.quat_apply(gq.reshape(-1, 4), torch.tensor([[1.0, 0.0, 0.0]], device=dev).expand(t * self.n_gates, 3)).reshape(t, self.n_gates, 3)
        ahead = ((centre - cam_est.view(t, 1, 3)) * n_w).sum(-1).cpu().numpy()
        uv_can = self.canon(uv).cpu().numpy()
        centre_np, R_np = centre.cpu().numpy(), R_wb.cpu().numpy()
        r_bc, off, flip = self.r_bc.cpu().numpy(), self.cam_off_b.cpu().numpy(), np.array([1.0, -1.0, -1.0])
        truth = (p_ref[idx] + org).cpu().numpy()
        org_np = org.cpu().numpy()
        gidx_all = gidx.cpu().numpy()
        if self.dump:
            try:
                omega, speed, t_now, gidx_np, lag_pose = self._dump_prep(idx, step, org, gidx)
                kp_np = kp.cpu().numpy()
            except Exception as ex:   # the dump is diagnostics only: it must never end a flight
                self._dump_fail(ex)
        uv_np = uv.cpu().numpy()
        for j in range(t):
            d_j = dets[j].cpu().numpy() if j < len(dets) else np.zeros((0, 4, 2), np.float32)
            self.stats["detections"] += len(d_j)
            G = self.gate_stats[int(gidx_all[j, 0])]
            gc = self.gate_cols
            ratio_j = self.ratio
            if self.ratio_grow > 0:
                ratio_j = min(self.ratio_max, self.ratio + self.ratio_grow * max(0.0, float(since_np[j]) - self.ratio_delay))
            in_win = bool(front[j, 0]) and rng_est[j, 0] <= self.max_range and ahead[j, 0] >= self.ahead_m and rng_est[j, 0] >= self.min_range
            m_px = self.edge_px
            u0 = uv_np[j, 0]
            in_img = in_win and bool(u0[:, 0].min() >= m_px and u0[:, 1].min() >= m_px and u0[:, 0].max() <= self.cam.width - m_px
                                     and u0[:, 1].max() <= self.cam.height - m_px)
            G[gc.index("frames")] += 1
            G[gc.index("window")] += in_win
            G[gc.index("window_in_img")] += in_img
            G[gc.index("dets")] += len(d_j)
            if len(d_j) and not in_win:
                G[gc.index("far" if rng_est[j, 0] > self.max_range or not front[j, 0] else
                           "close" if rng_est[j, 0] < self.min_range else "behind")] += len(d_j)
            ests, dets_px, acc_ids, wts = [], [], [], []
            for di, cnr in enumerate(d_j):
                c_det = cnr[[1, 0, 3, 2]].astype(np.float64)
                dets_px.append(c_det)                      # detector order TL, TR, BR, BL
                c_can = self.canon(torch.as_tensor(c_det, dtype=torch.float32).view(1, 1, 4, 2)).view(4, 2).numpy()
                edge = max(float(np.linalg.norm(np.roll(c_can, -1, axis=0) - c_can, axis=1).mean()), 1e-6)
                best, best_k = np.inf, -1
                if self.quality:
                    m_px = self.edge_px
                    if (c_det[:, 0].min() < m_px or c_det[:, 1].min() < m_px or c_det[:, 0].max() > self.cam.width - m_px
                            or c_det[:, 1].max() > self.cam.height - m_px):
                        self.stats["rejected_edge"] += 1
                        G[gc.index("edge")] += 1
                        continue
                for k in range(self.n_gates):
                    if self.exclude and int(gidx_all[j, k]) in self.exclude:
                        continue
                    if self.quality and (ahead[j, k] < self.ahead_m or rng_est[j, k] < self.min_range):
                        continue
                    if front[j, k] and rng_est[j, k] <= self.max_range:
                        score = float(np.sqrt(np.mean((uv_can[j, k] - c_can) ** 2))) / edge
                        if score < best:
                            best, best_k = score, k
                if best_k < 0 or best > ratio_j:
                    if self.quality and best_k < 0:
                        self.stats["rejected_geometry"] += 1
                    elif best_k >= 0:
                        G[gc.index("score")] += 1
                        if len(self.gate_scores[int(gidx_all[j, 0])]) < 4000:
                            self.gate_scores[int(gidx_all[j, 0])].append(best)
                    continue
                self.stats["associated"] += 1
                G[gc.index("assoc")] += 1
                if best > self.ratio:
                    self.stats["assoc_widened"] = self.stats.get("assoc_widened", 0) + 1
                ok, rvec, tvec = self.cv2.solvePnP(self.obj, c_det, self.K, None, flags=self.flag)
                if not ok:
                    continue
                tv = np.asarray(tvec, dtype=float).reshape(3)
                reproj = 0.0
                if self.quality or self.dump:
                    proj, _ = self.cv2.projectPoints(self.obj, rvec, tvec, self.K, None)
                    reproj = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - c_det) ** 2, axis=1))))
                if self.dump:
                    try:
                        self._log(j, int(idx[j]), float(t_now[j]), best_k, int(gidx_np[j, best_k]), best, c_det, edge, reproj, tv,
                                  centre_np[j, best_k], truth[j], R_np[j], lag_pose, float(omega[j]), float(speed[j]), kp_np[j, best_k])
                    except Exception as ex:
                        self._dump_fail(ex)
                w_fix = 1.0
                if self.quality and reproj > self.max_reproj:
                    if self.soft_reproj > self.max_reproj and reproj <= self.soft_reproj:
                        w_fix = self.max_reproj / reproj
                        self.stats["soft_reproj"] = self.stats.get("soft_reproj", 0) + 1
                    else:
                        self.stats["rejected_reproj"] += 1
                        G[gc.index("reproj")] += 1
                        continue
                v_w = R_np[j] @ (r_bc @ (flip * tv))
                ests.append(centre_np[j, best_k] - v_w - R_np[j] @ off)
                acc_ids.append(di)
                wts.append(w_fix)
            if self.keep_dets:
                self.last_dets[int(idx[j])] = (dets_px, acc_ids, uv_can[j, 0].copy(), float(rng_est[j, 0]))
            if ests:
                G[gc.index("fixed")] += 1
                G[gc.index("win_img_fixed")] += in_img
                wa = np.asarray(wts)
                m = np.average(ests, axis=0, weights=wa)
                e = int(idx[j])
                meas[e] = torch.as_tensor(m - org_np[j], device=dev, dtype=torch.float32)
                got[e] = True
                self.weight[e] = float(wa.max())
                self.last_fix_t[e] = t_ep[e]
                self.err_log.append(float(np.linalg.norm(m - truth[j])))
                if self.dump:
                    for key, val in (("env", e), ("t", t_now[j]), ("n", len(ests)), ("err", m - truth[j])):
                        self.frames[key].append(val)
        self.stats["fixes"] += int(got.sum())
        return meas, got

    def report_gates(self, names=None):
        cols = self.gate_cols
        print("[pilot] live fixes by target gate: " + " ".join(f"{c:>8s}" for c in ("gate",) + cols) + "  score p50/p90", flush=True)
        for g in sorted(self.gate_stats):
            sc = np.asarray(self.gate_scores[g]) if self.gate_scores[g] else np.zeros(1)
            nm = names[g] if names is not None and g < len(names) else str(g)
            print(f"[pilot]   gate {g:2d} {nm:>9s} " + " ".join(f"{int(v):8d}" for v in self.gate_stats[g])
                  + f"  {np.median(sc):.2f}/{np.percentile(sc, 90):.2f}", flush=True)

    def _dump_prep(self, idx, step, org, gidx):
        robot = self.env.scene["robot"]
        omega = robot.data.root_ang_vel_b[idx].norm(dim=-1).cpu().numpy()
        speed = robot.data.root_lin_vel_w[idx].norm(dim=-1).cpu().numpy()
        t_now = (step[idx].float() * self.env.step_dt).cpu().numpy()
        lag_pose = []
        for L in range(4):
            if L < len(self.buf):
                bp, _, bq = self.buf[len(self.buf) - 1 - L]
                lag_pose.append(((bp[idx] + org).cpu().numpy(), mu.matrix_from_quat(bq[idx]).cpu().numpy()))
            else:
                lag_pose.append(None)
        return omega, speed, t_now, gidx.cpu().numpy(), lag_pose

    def _dump_fail(self, ex):
        import traceback
        print(f"[pilot] live fix dump disabled after an error: {ex!r}\n{traceback.format_exc()}", flush=True)
        self.dump = False

    def _log(self, j, e, t_now, k, gate, score, c_det, edge, reproj, tv, centre, truth, R, lag_pose, omega, speed, kp_w):
        W, H = self.cam.width, self.cam.height
        margin = float(min(c_det[:, 0].min(), c_det[:, 1].min(), W - c_det[:, 0].max(), H - c_det[:, 1].max()))
        r_bc, off, flip = self.r_bc_np, self.off_np, np.array([1.0, -1.0, -1.0])
        t_true = flip * (r_bc.T @ (R.T @ (centre - (truth + R @ off))))              # gate centre from the true camera
        err_lag = np.full((4, 3), np.nan)
        for L, lp in enumerate(lag_pose):
            if lp is not None:
                p_L, R_L = lp[0][j], lp[1][j]
                err_lag[L] = centre - R_L @ (r_bc @ (flip * tv)) - R_L @ off - p_L
        for key, val in (("env", e), ("t", t_now), ("k", k), ("gate", gate), ("score", score), ("margin", margin), ("edge", edge),
                         ("reproj", reproj), ("range", float(np.linalg.norm(t_true))), ("omega", omega), ("speed", speed),
                         ("tvec", tv), ("tvec_true", t_true), ("err_lag", err_lag), ("corners", c_det), ("kp_world", kp_w),
                         ("R_wb", R), ("cam_true", truth + R @ off)):
            self.rows[key].append(val)

    def save(self, path):
        out = {f"det_{k}": np.asarray(v, dtype=np.float32) for k, v in self.rows.items()}
        out.update({f"frame_{k}": np.asarray(v, dtype=np.float32) for k, v in self.frames.items()})
        np.savez_compressed(path, **out)
        print(f"[pilot] live fix dump: {len(self.rows['env'])} detections, {len(self.frames['env'])} fixes -> {path}", flush=True)


class PilotVideo:
    """MP4 of one drone: third-person chase view (when the scene has a ``chase`` camera) over the FPV frame with the
    live detections drawn (green: accepted for a fix, yellow: other detections, blue: map projection of the target)."""

    def __init__(self, env, cmd, robot, out_path, ve, every, dt, ng, chase, caption):
        import cv2

        self.cv2, self.env, self.cmd, self.robot = cv2, env, cmd, robot
        self.ve, self.every, self.dt, self.ng, self.chase, self.caption = ve, max(1, every), dt, ng, chase, caption
        fpv = env.scene["fpv"]
        self.fw, self.fh = int(fpv.cfg.width), int(fpv.cfg.height)
        if chase:
            ch = env.scene["chase"]
            self.cw, self.chh = int(ch.cfg.width), int(ch.cfg.height)
            self.size = (max(self.cw, 2 * self.fw), self.chh + self.fh)
        else:
            self.size = (self.fw, self.fh)
        self.fps = 1.0 / (dt * self.every)
        self.path, self.frames = out_path, 0
        self.writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
        print(f"[pilot] video: env {ve}, {self.size[0]}x{self.size[1]} at {self.fps:.0f} fps -> {out_path}", flush=True)

    def _poly(self, img, pts, color, thick):
        cv2 = self.cv2
        p = [(int(round(float(x))), int(round(float(y)))) for x, y in pts]
        for k in range(4):
            cv2.line(img, p[k], p[(k + 1) % 4], color, thick, cv2.LINE_AA)
        for q in p:
            cv2.circle(img, q, 3, color, -1, cv2.LINE_AA)

    @torch.no_grad()
    def capture(self, step, live, live_fixes, extra=""):
        cv2, ve = self.cv2, self.ve
        if step % self.every or not bool(live[ve]):
            return
        fpv = self.env.scene["fpv"].data.output["rgb"][ve, ..., :3].cpu().numpy()
        img = np.ascontiguousarray(fpv[..., ::-1])
        n_det, n_acc = 0, 0
        ld = live_fixes.last_dets.get(ve) if live_fixes is not None else None
        if ld is not None:
            dets_px, acc_ids, proj, rng = ld
            self._poly(img, proj, (255, 140, 0), 1)
            for i, c in enumerate(dets_px):
                self._poly(img, c, (0, 220, 0) if i in acc_ids else (0, 200, 255), 2)
            n_det, n_acc = len(dets_px), len(acc_ids)
        cv2.putText(img, "FPV 75 deg | green: detection used for a fix  yellow: other detection  blue: map projection of the target",
                    (6, self.fh - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
        now = float(step) * self.dt
        passed = int(self.cmd.gates_passed_count[ve])
        spd = float(self.robot.data.root_lin_vel_w[ve].norm())
        lap = 1 if passed < self.ng // 2 else 2
        if self.chase:
            ch = self.env.scene["chase"].data.output["rgb"][ve, ..., :3].cpu().numpy()
            canvas = np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)
            canvas[: self.chh, : self.cw] = np.ascontiguousarray(ch[..., ::-1])
            canvas[self.chh:, : self.fw] = img
            x0, y = self.fw + 16, self.chh + 34
            lines = [f"t = {now:6.2f} s   lap {lap}   gates {passed:2d} / {self.ng}", f"speed {spd:4.1f} m/s   target gate {passed + 1 if passed < self.ng else self.ng}",
                     f"detections {n_det}  accepted {n_acc}", ""] + [c for c in self.caption.split("|")] + ([extra] if extra else [])
            for i, ln in enumerate(lines):
                cv2.putText(canvas, ln.strip(), (x0, y + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6 if i < 3 else 0.5,
                            (255, 255, 255) if i < 3 else (190, 190, 190), 1, cv2.LINE_AA)
            hud = f"t {now:6.2f} s   lap {lap}   gates {passed:2d}/{self.ng}   {spd:4.1f} m/s"
            cv2.rectangle(canvas, (0, 0), (self.cw, 30), (0, 0, 0), -1)
            cv2.putText(canvas, hud, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
            self.writer.write(canvas)
        else:
            cv2.rectangle(img, (0, 0), (self.fw, 24), (0, 0, 0), -1)
            cv2.putText(img, f"t {now:6.2f} s  lap {lap}  gates {passed:2d}/{self.ng}  {spd:4.1f} m/s  det {n_det} acc {n_acc}",
                        (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            self.writer.write(img)
        self.frames += 1

    def close(self):
        self.writer.release()
        print(f"[pilot] video written: {self.frames} frames ({self.frames / self.fps:.1f} s) -> {self.path}", flush=True)


class YoloPoseDumper:
    """Ultralytics YOLO-pose labels for the gate detector on full-resolution FPV frames.

    One row per gate in view: ``0 cx cy w h  x1 y1 2 ... x4 y4 2`` (normalised). The box is the projected extent of
    the outer frame (the deployed checkpoint's boxes are ~1.7x its inner-corner extent, i.e. the outer frame), the
    keypoints the inner corners in image order TL, TR, BR, BL. Every gate from two behind the target to seven ahead
    is labelled when its four inner corners are inside the image and it is within 40 m, so a stacked pair is labelled
    as two gates whichever of them is the target. Frames showing one of ``stacked`` are always kept, other frames with
    probability ``keep_plain`` (frames without any gate with a tenth of that), up to ``max_frames``.
    """

    def __init__(self, env, cmd, out_dir, tick_hz=5.0, keep_plain=0.3, stacked=(), max_frames=5000, seed=0, tag="run",
                 task=""):
        import cv2

        from drone_racer.assets.cameras import AIGP_CAMERA
        from drone_racer.perception.gpn import canonical_tltrbrbl
        from drone_racer.utils.gate_keypoint_projector import body_camera_rotation

        self.cv2, self.canon, self.env, self.cmd, self.cam = cv2, canonical_tltrbrbl, env, cmd, AIGP_CAMERA
        dev = env.device
        self.dev = dev
        self.r_bc = body_camera_rotation(AIGP_CAMERA.tilt_deg).to(dev).float()
        self.cam_off_b = torch.tensor([0.1, 0.0, 0.03], device=dev)
        self.tick_hz, self.keep_plain, self.max, self.tag = tick_hz, keep_plain, max_frames, tag
        self.stacked = set(int(g) for g in stacked)
        self.rng = np.random.default_rng(seed)
        self.out = out_dir
        self.img_dir, self.lbl_dir = os.path.join(out_dir, "images"), os.path.join(out_dir, "labels")
        os.makedirs(self.img_dir, exist_ok=True)
        os.makedirs(self.lbl_dir, exist_ok=True)
        self.count, self.n_labels, self.n_stacked, self.n_empty = 0, 0, 0, 0
        self.last_frame = torch.full((env.num_envs,), -1, dtype=torch.long, device=dev)
        c = AIGP_CAMERA
        self.meta = {"camera": {"fx": c.fx, "fy": c.fy, "cx": c.cx, "cy": c.cy, "width": c.width, "height": c.height,
                                "tilt_deg": c.tilt_deg}, "task": task, "tag": tag, "tick_hz": tick_hz, "keep_plain": keep_plain,
                     "stacked_gates": sorted(self.stacked), "label": "0 cx cy w h x1 y1 2 .. x4 y4 2; box = outer frame extent,"
                     " keypoints = inner corners TL,TR,BR,BL (image order); gates with all inner corners in view within 40 m"}
        print(f"[pilot] yolo dataset -> {out_dir} ({tick_hz} Hz, tilt {c.tilt_deg} deg, fx {c.fx:.1f})", flush=True)

    @torch.no_grad()
    def update(self, live):
        if self.count >= self.max:
            return
        env, cmd, dev = self.env, self.cmd, self.dev
        step = env.episode_length_buf
        frame = torch.floor(step.float() * env.step_dt * self.tick_hz).long()
        tick = ((frame != self.last_frame) | (step == 0)) & live
        self.last_frame = torch.where(tick, frame, self.last_frame)
        idx = torch.nonzero(tick, as_tuple=False).flatten()
        if idx.numel() == 0:
            return
        t = idx.numel()
        robot = env.scene["robot"]
        rp, rq = robot.data.root_pos_w[idx], robot.data.root_quat_w[idx]
        ng = cmd.num_gates
        gidx = (cmd.next_gate_idx[idx].long().unsqueeze(1) + torch.arange(-2, 8, device=dev)).clamp(0, ng - 1)
        K = gidx.shape[1]
        link = cmd.track.data.object_link_pos_w[idx.unsqueeze(1), gidx]
        gq = cmd.track.data.object_quat_w[idx.unsqueeze(1), gidx]
        centre = cmd._gate_center_w(link)
        kp = cmd._compute_keypoints_w(centre.reshape(-1, 3), gq.reshape(-1, 4)).reshape(t, K, 8, 3)
        R_wb = mu.matrix_from_quat(rq)
        cam = rp + (R_wb @ self.cam_off_b.view(3, 1)).squeeze(-1)
        p_b = torch.einsum("tji,tgkj->tgki", R_wb, kp - cam.view(t, 1, 1, 3))
        p_gl = p_b @ self.r_bc
        depth = -p_gl[..., 2]
        d = depth.clamp(min=0.05)
        W, H = self.cam.width, self.cam.height
        uv = torch.stack([self.cam.fx * p_gl[..., 0] / d + self.cam.cx, self.cam.cy - self.cam.fy * p_gl[..., 1] / d], -1)
        inner = self.canon(uv[:, :, :4])
        outer = uv[:, :, 4:8]
        rng_c = (centre - cam.unsqueeze(1)).norm(dim=-1)
        inside = ((inner[..., 0] >= 0) & (inner[..., 0] < W) & (inner[..., 1] >= 0) & (inner[..., 1] < H)).all(-1)
        ok = inside & (depth > 0.3).all(-1) & (rng_c <= 40.0)
        x0 = outer[..., 0].min(-1).values.clamp(0, W - 1)
        x1 = outer[..., 0].max(-1).values.clamp(0, W - 1)
        y0 = outer[..., 1].min(-1).values.clamp(0, H - 1)
        y1 = outer[..., 1].max(-1).values.clamp(0, H - 1)
        ok = ok & ((x1 - x0) >= 6) & ((y1 - y0) >= 6)
        rgb = env.scene["fpv"].data.output["rgb"][idx, ..., :3]
        inner_np, ok_np, gidx_np = inner.cpu().numpy(), ok.cpu().numpy(), gidx.cpu().numpy()
        box_np = torch.stack([x0, y0, x1, y1], -1).cpu().numpy()
        key_np = (centre / 0.5).round().cpu().numpy().astype(np.int64)
        step_np, idx_np = step[idx].cpu().numpy(), idx.cpu().numpy()
        for j in range(t):
            rows, seen, has_st = [], set(), False
            for k in range(K):
                if not ok_np[j, k]:
                    continue
                key = tuple(key_np[j, k])
                if key in seen:
                    continue
                seen.add(key)
                bx0, by0, bx1, by1 = box_np[j, k]
                kps = " ".join(f"{c[0] / W:.6f} {c[1] / H:.6f} 2" for c in inner_np[j, k])
                rows.append(f"0 {(bx0 + bx1) / 2 / W:.6f} {(by0 + by1) / 2 / H:.6f} {(bx1 - bx0) / W:.6f} {(by1 - by0) / H:.6f} {kps}")
                has_st = has_st or int(gidx_np[j, k]) in self.stacked
            keep = has_st or (self.rng.random() < (self.keep_plain if rows else 0.1 * self.keep_plain))
            if not keep:
                continue
            stem = f"{self.tag}_e{int(idx_np[j]):02d}_{int(step_np[j]):06d}"
            bgr = np.ascontiguousarray(rgb[j].cpu().numpy()[..., ::-1])
            self.cv2.imwrite(os.path.join(self.img_dir, stem + ".jpg"), bgr, [self.cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(self.lbl_dir, stem + ".txt"), "w") as f:
                f.write("\n".join(rows) + ("\n" if rows else ""))
            self.count += 1
            self.n_labels += len(rows)
            self.n_stacked += int(has_st)
            self.n_empty += int(not rows)
            if self.count >= self.max:
                break

    def close(self):
        self.meta.update({"frames": self.count, "labels": self.n_labels, "frames_with_stacked_gate": self.n_stacked,
                          "frames_without_gates": self.n_empty})
        with open(os.path.join(self.out, "meta.json"), "w") as f:
            json.dump(self.meta, f, indent=2)
        print(f"[pilot] yolo dataset: {self.count} frames, {self.n_labels} gate labels, {self.n_stacked} frames with a stacked gate,"
              f" {self.n_empty} without gates -> {self.out}", flush=True)


class MeasuredFixErrors:
    """Gate-fix errors replayed from a PnP probe raw capture (``eval_pilot.py --pnp_probe`` writes ``<out>_raw.npz``).

    A fix draws the error of a real detection of a gate at about the same range, then keeps replaying consecutive
    detections of that same recorded gate track (probe ticks, 10 Hz) while the range stays within 0.75 m, so the error
    keeps the detector's time correlation and heavy tail. The recorded error is the gate centre's position error in the
    camera optical frame; it is rotated through the current camera attitude into the world, and the drone position
    estimate error implied by the fix is its negative. Fixes are dropped with the probe's detection rate for the range.
    """

    def __init__(self, raw_path, solver, detect_json, n_envs, device, r_bc):
        d = np.load(raw_path)
        err = d["err_sqpnp" if solver == "sqpnp" else "err_ippe"].astype(np.float32)
        ok = np.all(np.isfinite(err), axis=1)
        env, t, gate, pos, err = d["env"][ok], d["t"][ok], d["gate"][ok], d["pos"][ok], err[ok]
        order = np.lexsort((t, gate, env))
        env, t, gate = env[order], t[order], gate[order]
        self.err, self.rng = err[order], np.linalg.norm(pos[order], axis=1)
        same = (env[1:] == env[:-1]) & (gate[1:] == gate[:-1]) & ((t[1:] - t[:-1]) < 0.25)
        self.next = np.full(len(self.err), -1, dtype=np.int64)
        self.next[:-1][same] = np.arange(1, len(self.err))[same]
        self.bin_w = 0.5
        b = (self.rng / self.bin_w).astype(int)
        self.bins = [np.nonzero(b == k)[0] for k in range(int(b.max()) + 1)]
        self.det = []
        if detect_json:
            for key, st in json.load(open(detect_json))["bins"].items():
                lo, hi = (float(x) for x in key.rstrip("m").split("-"))
                if st.get("detection_rate") is not None:
                    self.det.append((lo, hi, float(st["detection_rate"])))
        self.cur = np.full(n_envs, -1, dtype=np.int64)
        self.t_adv = np.zeros(n_envs)
        self.dev, self.r_bc = device, r_bc
        self.flip = torch.tensor([1.0, -1.0, -1.0], device=device)
        self.accepted = self.dropped = self.gated = 0
        print(f"[pilot] measured fix errors: {len(self.err)} detections from {raw_path} ({solver}), median "
              f"{np.median(np.linalg.norm(self.err, axis=1)):.3f} m; detection-rate bins {len(self.det)}", flush=True)

    def _draw(self, r):
        k = min(int(r / self.bin_w), len(self.bins) - 1)
        for spread in range(len(self.bins)):
            pools = [self.bins[kk] for kk in {k - spread, k + spread} if 0 <= kk < len(self.bins) and len(self.bins[kk])]
            if pools:
                pool = np.concatenate(pools)
                return int(pool[np.random.randint(len(pool))])
        return int(np.random.randint(len(self.err)))

    def _detect_prob(self, r):
        if not self.det:
            return 1.0
        for lo, hi, rate in self.det:
            if lo <= r < hi:
                return rate
        return self.det[-1][2] if r >= self.det[-1][1] else self.det[0][2]

    def measure(self, fix, rel, now, quat):
        """Implied position-estimate error (N, 3) for envs whose fix produced a detection, and that detection mask."""
        e_meas = torch.zeros(fix.shape[0], 3, device=self.dev)
        got = torch.zeros_like(fix)
        ids = torch.nonzero(fix, as_tuple=False).flatten().cpu().numpy()
        if len(ids) == 0:
            return e_meas, got
        ranges = rel[torch.as_tensor(ids, device=self.dev)].norm(dim=-1).cpu().numpy()
        use_env, use_idx = [], []
        for e, r in zip(ids, ranges):
            if np.random.rand() > self._detect_prob(r):
                self.dropped += 1
                continue
            c = self.cur[e]
            if c >= 0 and now - self.t_adv[e] >= 0.1:
                c = self.next[c]
                self.t_adv[e] = now
            if c < 0 or abs(self.rng[c] - r) > 0.75:
                c = self._draw(r)
                self.t_adv[e] = now
            self.cur[e] = c
            use_env.append(int(e)); use_idx.append(int(c))
        if not use_env:
            return e_meas, got
        ee = torch.as_tensor(use_env, device=self.dev, dtype=torch.long)
        err = torch.as_tensor(self.err[use_idx], device=self.dev)
        v_w = (mu.matrix_from_quat(quat[ee]) @ (self.r_bc @ (self.flip * err).unsqueeze(-1))).squeeze(-1)
        e_meas[ee] = -v_w
        got[ee] = True
        self.accepted += len(use_env)
        return e_meas, got


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.episode_length_s = args.episode_s
    if args.stall_s > 0 and getattr(cfg.terminations, "stalled", None) is not None:
        # The training env ends an attempt after 4 s without getting 5 cm closer to the next gate. A slow pilot turning
        # round a gate it has just flown (G3 -> G4) needs about 6 s of planned flight before it closes on the next gate,
        # so the pilot is scored with a longer window that still ends an attempt that hovers or wanders.
        cfg.terminations.stalled.params["no_progress_steps"] = int(round(args.stall_s / (cfg.sim.dt * cfg.decimation)))
    if args.video_out and args.video_chase:
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import TiledCameraCfg

        # third-person camera 3.2 m behind and 1.3 m above the body, pitched 18 deg down (same mount convention as the FPV)
        cfg.scene.chase = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/body/chase",
            offset=TiledCameraCfg.OffsetCfg(pos=(-3.2, 0.0, 1.3), rot=(0.9877, 0.0, 0.1564, 0.0), convention="world"),
            data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=30.0, clipping_range=(0.05, 400.0)),
            width=1280, height=720)
    if args.bc_dump:
        cfg.observations.policy.enable_corruption = False     # clean labels; the cloner adds its own noise
    if args.obs_ang_blend >= 0:
        for term in ("gate_uv", "next_gate_uv"):
            getattr(cfg.observations.policy, term).params["angular_fallback_blend"] = args.obs_ang_blend
    env = gym.make(args.task, cfg=cfg)
    obs_cur, _ = env.reset(seed=args.seed)
    bc_rows = {k: [] for k in ("obs", "critic", "act", "env", "tgt", "dhat", "tw_model")}
    dart_sig = dart_n = None
    if args.bc_action_noise > 0:
        torch.manual_seed(args.seed)
    u = env.unwrapped
    dev, dt, N = u.device, u.step_dt, args.num_envs
    robot = u.scene["robot"]
    cmd = u.command_manager.get_term("target")
    act = u.action_manager.get_term("control_action")
    c2, c1, c0 = [float(x) for x in act._thrust_curve]
    wmax = act._max_body_rates.float()
    t2w_cap = float(act.cfg.thrust_to_weight_max)
    blend = float(act.cfg.action_squash_blend)
    ng = cmd.num_gates
    gpn_dump = None
    if args.dump_gpn_dataset:
        # the pilot flies whole laps without learning, so the recorded sequences cover every gate of both laps
        from drone_racer.perception.gpn_dataset import GpnDatasetDumper
        gpn_dump = GpnDatasetDumper(u, cmd, args.dump_gpn_dataset,
                                    {"task": args.task, "controller": "learning-free pilot (drone_racer/training/eval_pilot.py)", "seed": args.seed},
                                    max_samples=args.dump_max_samples)
    pnp_probe = None
    if args.pnp_probe:
        from drone_racer.envs.q2_live_perception import MODEL_PATH
        from drone_racer.perception.pnp_probe import PnpProbe
        pnp_probe = PnpProbe(u, cmd, args.pnp_probe, MODEL_PATH, tick_hz=args.pnp_probe_hz)
    yolo_dump = None
    if args.dump_yolo_dataset:
        yolo_dump = YoloPoseDumper(u, cmd, args.dump_yolo_dataset, tick_hz=args.dump_yolo_hz, keep_plain=args.dump_yolo_keep_plain,
                                   stacked=[int(g) for g in args.dump_yolo_stacked.split(",") if g.strip()], max_frames=args.dump_yolo_max,
                                   seed=args.seed, tag=args.dump_yolo_tag, task=args.task)
    video = None
    if args.video_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.video_out)), exist_ok=True)
        video = PilotVideo(u, cmd, robot, args.video_out, args.video_env, args.video_every, dt, ng, args.video_chase, args.video_caption)
    fix_errors = None
    if args.fix_error_table:
        from drone_racer.assets.cameras import AIGP_CAMERA
        from drone_racer.utils.gate_keypoint_projector import body_camera_rotation
        fix_errors = MeasuredFixErrors(args.fix_error_table, args.fix_error_solver, args.fix_detect_json, N, dev,
                                       body_camera_rotation(AIGP_CAMERA.tilt_deg).to(dev).float())
    live_fixes = None
    if args.live_fixes:
        from drone_racer.envs.q2_live_perception import MODEL_PATH as LIVE_MODEL_PATH
        live_det = None
        if args.live_detector == "gatenet":
            from drone_racer.perception.gatenet_live import GateNetLiveDetector
            live_det = GateNetLiveDetector(args.gatenet_model, dev, thresh=args.gatenet_thresh)
        live_fixes = LiveGateFixes(u, cmd, LIVE_MODEL_PATH, N, dev, solver=args.live_fix_solver, n_gates=args.live_fix_gates,
                                   ratio=args.live_fix_ratio, max_range_m=args.live_fix_range_m,
                                   oracle_assoc=args.live_fix_oracle_assoc, quality=args.live_fix_quality,
                                   ahead_m=args.live_fix_ahead_m, min_range_m=args.live_fix_min_range_m,
                                   edge_px=args.live_fix_edge_px, max_reproj_px=args.live_fix_max_reproj_px,
                                   lag_steps=args.live_fix_lag_steps,
                                   # virtual targets (timing line, shadow gates) have no frame to see: never fix on them
                                   exclude_gates=[int(g) for g in args.live_fix_exclude_gates.split(",") if g.strip()]
                                   + [int(i) for i, _ in getattr(cmd.cfg, "gate_inner_half_override", ())],
                                   detector=live_det, soft_reproj_px=args.live_fix_soft_reproj_px,
                                   ratio_grow=args.live_fix_ratio_grow, ratio_delay_s=args.live_fix_ratio_delay_s,
                                   ratio_max=args.live_fix_ratio_max)
        live_fixes.dump = bool(args.live_fix_dump)
        live_fixes.keep_dets = bool(args.video_out)
    virtual = {int(i) for i, _ in getattr(cmd.cfg, "gate_inner_half_override", ())}
    ac = act.cfg
    try:
        sim_mass = float(robot.root_physx_view.get_masses()[0].sum())
    except Exception:
        sim_mass = float("nan")
    print(f"[pilot] plant: cfg mass {act._mass:.3f} kg, sim mass {sim_mass:.3f} kg, gravity {tuple(u.sim.cfg.gravity)}, "
          f"thrust curve {tuple(round(float(x), 3) for x in act._thrust_curve)}, t2w max {t2w_cap}, "
          f"latency {tuple(ac.action_latency_steps)}, reset T/W {tuple(ac.reset_thrust_to_weight_range)}, drag {ac.drag_coef}, "
          f"airspeed wmax {ac.airspeed_thrust_wmax}, dr t2w {ac.dr_t2w_scale}, dr tau_up {ac.dr_tau_up}, dt {dt}, "
          f"max rates {tuple(ac.max_body_rates)}, rate poles {tuple(ac.rate_poles)}, acc caps {tuple(ac.rate_acc_caps)}, "
          f"inertia {tuple(ac.inertia_diag)}, arm {ac.arm_length:.3f} m, km/kf {ac.yaw_torque_coef / ac.thrust_coef:.4f} m", flush=True)

    # ---------------- map (env 0, env-local) and path ----------------
    org = u.scene.env_origins
    gpos = (cmd._gate_center_w(cmd.track.data.object_link_pos_w[0]) - org[0]).cpu().numpy()     # (G,3) opening centres
    gq = cmd.track.data.object_quat_w[0]
    gn = mu.quat_apply(gq, torch.tensor([[1.0, 0.0, 0.0]], device=dev).expand(ng, 3)).cpu().numpy()
    gn[:, 2] = 0.0
    gn /= np.linalg.norm(gn, axis=1, keepdims=True).clip(1e-6)
    start = (robot.data.root_pos_w[0] - org[0]).cpu().numpy()
    wps, kind, gate_of_wp = [start.copy()], ["start"], [-1]
    real_idx = [k for k in range(ng) if k not in virtual]
    for k in range(ng):
        c, n = gpos[k], gn[k]
        if k in virtual:
            wps += [c]; kind += ["virtual"]; gate_of_wp += [k]
            continue
        d = args.approach_m
        stacked_turn = False
        # stacked turnaround: previous REAL gate at the same place, crossed the other way, nothing virtual between
        prev_real = [j for j in real_idx if j < k]
        if prev_real:
            j = prev_real[-1]
            same_xy = np.linalg.norm(gpos[j, :2] - c[:2]) < 0.6 and float(gn[j] @ n) < -0.5
            if same_xy and not any(j < v < k for v in virtual):
                turn = gpos[j] + (args.turn_out_m if args.turn_out_m > 0 else d + 0.9) * gn[j]
                turn[2] = gpos[j, 2] + args.turn_z_frac * (c[2] - gpos[j, 2])
                wps += [turn]; kind += ["turn"]; gate_of_wp += [-1]
                stacked_turn = True
        if args.level_approach_m > d and not stacked_turn:
            # level at gate height this far out, so the climb or descent from the previous gate is over before the gate
            # has to be in view: the FPV camera loses a gate approached from above (G1 after the stacked G0-upper)
            L = args.level_approach_m
            prev_wp = wps[-1]
            from_start = kind[-1] == "start"      # the pad already faces the first gate: no lengthening (it would back up)
            u_in = (c - L * n) - prev_wp
            if args.level_turn_m > 0 and not from_start and np.linalg.norm(u_in[:2]) > 1e-6:
                ang = math.degrees(math.acos(float(np.clip(u_in[:2] @ n[:2] / np.linalg.norm(u_in[:2]), -1.0, 1.0))))
                L += args.level_turn_m * max(0.0, ang - 30.0) / 90.0
            if not from_start:
                L += args.level_climb_k * abs(float(c[2] - prev_wp[2]))
            L = min(L, max(args.level_max_m, args.level_approach_m))
            if L > args.level_approach_m + 0.05:
                print(f"[pilot] gate {k}: level approach {L:.1f} m", flush=True)
            wps += [c - L * n]; kind += ["level"]; gate_of_wp += [k]
        wps += [c - d * n, c, c + d * n]; kind += ["approach", "gate", "exit"]; gate_of_wp += [k, k, k]
    # Path repair: a leg that re-crosses a real gate's plane inside its frame zone (a hairpin back past the gate just
    # flown, like G3 -> G4, where v3 flew back through G3's opening) would strike the frame or credit a reverse pass.
    # Insert a detour waypoint beside that gate, clear of its frame, and re-plan until no leg does.
    zone = args.frame_half_m + args.frame_margin_m
    phys = []                                   # unique physical real gates: centre, normal, lateral axis, index
    for k in real_idx:
        if not any(np.linalg.norm(gpos[k] - c) < 0.05 and float(gn[k] @ nn) > 0.99 for c, nn, _, _ in phys):
            phys.append((gpos[k], gn[k], np.array([-gn[k][1], gn[k][0], 0.0]), k))
    repairs = []
    for _ in range(30):
        W = np.asarray(wps, dtype=float)
        W[:, 2] = np.maximum(W[:, 2], 0.9)
        path, wp_at = catmull_rom(W, 0.05)
        path[:, 2] = np.maximum(path[:, 2], 0.8)
        if args.leg_alt_m > 0:
            # fly the legs high and come down to gate height only over the last approach_m + 1.5 m
            centres = np.array([int(wp_at[j]) for j, kd_ in enumerate(kind) if kd_ in ("gate", "virtual")])
            if len(centres):
                away = np.abs(np.arange(len(path))[:, None] - centres[None, :]).min(axis=1) * 0.05
                w = np.clip((away - args.approach_m) / 1.5, 0.0, 1.0)
                path[:, 2] += w * np.maximum(args.leg_alt_m - path[:, 2], 0.0)
        planned = [int(wp_at[j]) for j, kd_ in enumerate(kind) if kd_ == "gate"]
        bad = None
        for c, nn, t, k in phys:
            sd = (path - c) @ nn
            for i in np.where(np.sign(sd[:-1]) * np.sign(sd[1:]) < 0)[0]:
                lat, vert = float((path[i] - c) @ t), float(path[i, 2] - c[2])
                if abs(lat) >= zone or abs(vert) >= zone:
                    continue
                if any(abs(int(i) - pi) <= 40 and np.linalg.norm(path[pi] - c) < 0.3 for pi in planned):
                    continue
                if bad is None or i < bad[0]:
                    bad = (int(i), c, t, lat, k, nn)
        if bad is None:
            break
        i, c, t, lat, k, nn = bad
        j = int(np.searchsorted(wp_at, i, side="right")) - 1          # leg wps[j] -> wps[j+1] holds the crossing
        side = np.sign(lat) if abs(lat) > 0.05 else (np.sign(float((W[min(j + 1, len(W) - 1)] - c) @ t)) or 1.0)
        prior = sum(1 for r in repairs if np.linalg.norm(r[1] - c) < 0.05)
        # clear of the frame by detour_clear_m: under drift the turn round a gate just flown has no gate fix (the next
        # gate is far), and v6 clipped G3's side post with 1.3 m of clearance
        r_side = max(args.frame_half_m + args.detour_clear_m, zone + 0.4) + 0.5 * prior
        a_from = float((W[j] - c) @ nn)
        a_from = math.copysign(min(max(abs(a_from), 1.0), args.approach_m), a_from if abs(a_from) > 1e-6 else -1.0)
        # two points: beside the gate on the side the leg leaves from, then level with its plane outside the frame, so the
        # turn runs parallel to the frame instead of cutting diagonally past the post (a single detour gave 1.2 m)
        det_back = c + side * r_side * t + a_from * nn
        det = c + side * r_side * t
        wps[j + 1:j + 1] = [det_back, det]; kind[j + 1:j + 1] = ["detour", "detour"]; gate_of_wp[j + 1:j + 1] = [-1, -1]
        repairs.append((j + 1, c, det))
        print(f"[pilot] path repair: leg {j} re-crossed gate {k} at lateral {lat:+.2f} m -> detour "
              f"({det[0]:.2f}, {det[1]:.2f}, {det[2]:.2f})", flush=True)
    else:
        print("[pilot] path repair: gave up after 30 detours", flush=True)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    tang = np.gradient(path, s, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True).clip(1e-6)
    dtan = np.gradient(tang, s, axis=0); kappa = np.linalg.norm(dtan, axis=1)
    # speed profile
    v = np.minimum(args.cruise, np.sqrt(args.acc_lat / np.maximum(kappa, 1e-3)))
    for w, kd_ in zip(W, kind):
        i = int(np.argmin(np.linalg.norm(path - w, axis=1)))
        near = np.abs(s - s[i]) < 1.0
        if kd_ in ("gate", "virtual"):
            v[near] = np.minimum(v[near], args.gate_speed)
        elif kd_ == "turn":
            v[np.abs(s - s[i]) < 1.5] = np.minimum(v[np.abs(s - s[i]) < 1.5], args.turn_speed)
    v[0] = 0.3
    for i in range(1, len(v)):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * args.acc * seg[i - 1]))
    v[-1] = min(v[-1], args.gate_speed)
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * args.acc * seg[i]))
    lap_len = float(s[-1]); t_plan = float(np.sum(seg / np.maximum(0.5 * (v[:-1] + v[1:]), 0.1)))
    print(f"[pilot] path {lap_len:.1f} m through {ng} targets ({len(virtual)} virtual), planned time {t_plan:.1f} s, "
          f"v {v.min():.2f}..{v.max():.2f} m/s, min path z {path[:,2].min():.2f} m", flush=True)
    try:   # obstacles from the track file (spawned env-local, like the start pad): planned clearance to each
        import yaml
        ty = os.environ.get("Q3_TRACK_YAML", "")
        if ty:
            tp = ty if os.path.isabs(ty) else str(Path(__file__).parents[1] / "tracks" / ty)
            obs = (yaml.safe_load(open(tp)) or {}).get("obstacles") or []
            for o in obs:
                d_xy = np.linalg.norm(path[:, :2] - np.asarray(o["pos"][:2], float), axis=1) - float(o.get("radius", 0.0))
                i = int(np.argmin(d_xy))
                print(f"[pilot] planned clearance to {o.get('id', '?')} at ({o['pos'][0]:.2f}, {o['pos'][1]:.2f}): "
                      f"{d_xy[i]:.2f} m (path s {s[i]:.1f} m)", flush=True)
    except Exception as ex:
        print(f"[pilot] obstacle clearance check skipped: {ex!r}", flush=True)
    Pt = torch.tensor(path, dtype=torch.float32, device=dev)
    Tt = torch.tensor(tang, dtype=torch.float32, device=dev)
    Vt = torch.tensor(v, dtype=torch.float32, device=dev)
    St = torch.tensor(s, dtype=torch.float32, device=dev)
    M = len(path)

    # ---------------- per-env state ----------------
    idx = torch.zeros(N, dtype=torch.long, device=dev)
    ez_int = torch.zeros(N, device=dev)
    e_p = torch.zeros(N, 3, device=dev); e_v = torch.zeros(N, 3, device=dev)
    last_fix = torch.full((N,), -1e9, device=dev)
    yaw_hold = torch.zeros(N, device=dev)
    yaw_wait = [float(x) for x in args.yaw_wait.split(",")] if args.yaw_wait else None
    wait_fac = torch.ones(N, device=dev)
    wait_steps = torch.zeros(N, device=dev)
    est_rows = {k: [] for k in ("t", "live", "pos", "e_p", "e_v", "tgt", "idx", "fix", "wait")}
    gates = torch.zeros(N, dtype=torch.long, device=dev)
    settled = torch.zeros(N, dtype=torch.bool, device=dev)
    steps = torch.zeros(N, dtype=torch.long, device=dev)
    finish = torch.full((N,), -1, dtype=torch.long, device=dev)
    term_names = list(u.termination_manager.active_terms)
    cause = torch.zeros(N, dtype=torch.long, device=dev)
    fm_pos = torch.zeros(N, 3, device=dev); fm_vel = torch.zeros(N, 3, device=dev); fm_tgt = torch.zeros(N, dtype=torch.long, device=dev)
    fm_step = torch.full((N,), -1, dtype=torch.long, device=dev)
    clear_margin = []            # per credited crossing: 0.75 - max(|lateral|, |vertical|) (m) at the opening
    track_err = []
    traj = {"pos": [], "ref": [], "gates": [], "tw_cmd": [], "tw_model": [], "sf_meas": [], "dhat": [], "clamp": [], "s_yaw": [], "quat": [], "yaw_cmd": [], "tgt": [], "t": []}
    alpha = math.exp(-dt / max(args.noise_tau_s, 1e-3))
    horizon = int(u.max_episode_length)
    zhat = torch.tensor([0.0, 0.0, 1.0], device=dev)
    win = torch.arange(-10, 80, device=dev)
    hold_steps = int(round(args.hold_s / dt))
    # disturbance observer: modelled thrust through a first-order motor lag vs the measured acceleration
    d_hat = torch.zeros(N, 3, device=dev)
    tw_lag = torch.ones(N, device=dev)
    v_prev = robot.data.root_lin_vel_w.clone()
    zb_prev = mu.matrix_from_quat(robot.data.root_quat_w)[:, :, 2].clone()
    # The real drone reports IMU at 50 Hz over MSP (spec VADR-TS-005), so the pilot can run slower than the sim step:
    # it reads state and issues a new command every `decim` steps and holds the command in between.
    decim = max(1, int(round(1.0 / (dt * max(args.ctrl_hz, 1e-3)))))
    dt_c = decim * dt
    hist = collections.deque(maxlen=int(round(args.state_delay_ms / 1000.0 / dt)) + 1)
    k_lag = dt_c / max(args.motor_tau_s, dt_c)
    k_dob = dt_c / max(args.dob_tau_s, dt_c)
    print(f"[pilot] control at {1.0 / dt_c:.0f} Hz (every {decim} sim steps), state {args.state_delay_ms:.0f} ms old", flush=True)
    clamp_prev = torch.zeros(N, dtype=torch.bool, device=dev)     # a rotor hit 0 or max on the last step (plant truth)
    omega_hat = torch.zeros(N, 3, device=dev); w_sent_prev = torch.zeros(N, 3, device=dev)   # rate observer state
    q_att = torch.zeros(N, 4, device=dev); q_att[:, 0] = 1.0       # the same attitude error as a quaternion
    e_att = torch.zeros(N, 3, device=dev)                          # attitude error the controller flies against (rad)
    a_att = math.exp(-dt_c / max(args.att_noise_tau_s, 1e-3))
    clamp_steps = torch.zeros(N, device=dev); live_steps = torch.zeros(N, device=dev)

    def thrust_u(tw: torch.Tensor) -> torch.Tensor:
        tw = tw.clamp(0.05, 0.95 * t2w_cap)
        if abs(c2) < 1e-9:
            uu = (tw - c0) / c1
        else:
            uu = (-c1 + torch.sqrt((c1 * c1 - 4.0 * c2 * (c0 - tw)).clamp_min(0.0))) / (2.0 * c2)
        return uu.clamp(0.0, 1.0)

    def max_scale(base, dirn, lo, hi):
        """Largest s in [0, 1] with lo <= base + s * dirn <= hi on every rotor (base assumed feasible)."""
        up = torch.where(dirn > 1e-9, (hi - base) / dirn.clamp_min(1e-9), torch.full_like(dirn, 1e9))
        dn = torch.where(dirn < -1e-9, (lo - base) / dirn.clamp_max(-1e-9), torch.full_like(dirn, 1e9))
        return torch.minimum(up, dn).min(dim=-1).values.clamp(0.0, 1.0)

    def invert_squash(a: torch.Tensor) -> torch.Tensor:
        a = a.clamp(-0.98, 0.98)
        if blend <= 0.0:
            return a
        x = a.clone()
        for _ in range(12):   # solve (1-b) x + b tanh(x) = a on |x| < 1
            f = (1 - blend) * x + blend * torch.tanh(x) - a
            x = (x - f / ((1 - blend) + blend * (1 - torch.tanh(x) ** 2))).clamp(-1.0, 1.0)
        return x

    vc_counts = [0, 0]
    gpos_t = torch.tensor(gpos, dtype=torch.float32, device=dev)
    gn_t = torch.tensor(gn, dtype=torch.float32, device=dev)
    if args.fix_view_cone:
        from drone_racer.assets.cameras import AIGP_CAMERA as _CAM
        from drone_racer.utils.gate_keypoint_projector import body_camera_rotation

        _r_bc = body_camera_rotation(_CAM.tilt_deg).to(dev).float()
        _off = torch.tensor([0.1, 0.0, 0.03], device=dev)                       # FPV camera mount on the body
        _sl = torch.tensor([0.75, -0.75, -0.75, 0.75], device=dev)              # inner corners: lateral, up in the gate plane
        _su = torch.tensor([0.75, 0.75, -0.75, -0.75], device=dev)
        print(f"[pilot] synthetic fixes need the target gate in view: tilt {_CAM.tilt_deg} deg, fx {_CAM.fx:.1f}", flush=True)

        def fix_in_view(gc, gnn, p, quat):
            up = torch.tensor([0.0, 0.0, 1.0], device=dev).expand_as(gnn)
            lat = torch.cross(up, gnn, dim=-1)
            lat = lat / lat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            corners = gc.unsqueeze(1) + _sl.view(1, 4, 1) * lat.unsqueeze(1) + _su.view(1, 4, 1) * up.unsqueeze(1)
            R = mu.matrix_from_quat(quat)
            cam = p + (R @ _off.view(3, 1)).squeeze(-1)
            p_gl = torch.einsum("nji,nkj->nki", R, corners - cam.unsqueeze(1)) @ _r_bc
            d = -p_gl[..., 2]
            u = _CAM.fx * p_gl[..., 0] / d.clamp(min=1e-3) + _CAM.cx
            v = _CAM.cy - _CAM.fy * p_gl[..., 1] / d.clamp(min=1e-3)
            m = args.fix_view_margin_px
            return ((d > 0.3) & (u >= m) & (u <= _CAM.width - m) & (v >= m) & (v <= _CAM.height - m)).all(dim=-1)

    learner, use_pilot = None, torch.zeros(N, dtype=torch.bool, device=dev)
    if args.policy_ckpt:
        lsd = torch.load(args.policy_ckpt, map_location=dev, weights_only=False)["model_state_dict"]
        lks = sorted({int(k.split(".")[1]) for k in lsd if k.startswith("actor.") and k.endswith(".weight")})
        mods = []
        for i, k in enumerate(lks):
            lin = torch.nn.Linear(lsd[f"actor.{k}.weight"].shape[1], lsd[f"actor.{k}.weight"].shape[0]).to(dev)
            lin.weight.data.copy_(lsd[f"actor.{k}.weight"]); lin.bias.data.copy_(lsd[f"actor.{k}.bias"])
            mods += [lin] + ([torch.nn.ReLU()] if i < len(lks) - 1 else [])
        learner = torch.nn.Sequential(*mods).eval()
        l_mean, l_std = lsd["actor_obs_normalizer._mean"].to(dev), lsd["actor_obs_normalizer._std"].to(dev)
        dag_err, dag_n = torch.zeros(4, device=dev), 0
        print(f"[pilot] DAgger: flying {args.policy_ckpt} (pilot flies with p={args.dagger_beta})", flush=True)
    for step in range(horizon):
        with torch.inference_mode():
            tw_lag_prev = tw_lag.clone()
            p_true = robot.data.root_pos_w - org
            vel_true = robot.data.root_lin_vel_w
            live = ~settled
            hist.append((p_true.clone(), vel_true.clone(), robot.data.root_quat_w.clone(), robot.data.root_ang_vel_b.clone()))
            # drifting estimate (+ gate fixes), advanced every simulation step
            if args.pos_noise_m > 0 or args.vel_noise_mps > 0:
                sig_axes = torch.tensor([1.0, 1.0, (args.pos_noise_z_m / args.pos_noise_m) if (args.pos_noise_z_m >= 0 and args.pos_noise_m > 0) else 1.0], device=dev)
                if args.drift_model == "vio":
                    a_v = math.exp(-dt / max(args.vio_vel_tau_s, 1e-3))
                    e_v = (a_v * e_v + math.sqrt(1 - a_v * a_v) * args.vel_noise_mps * torch.randn_like(e_v)).clamp(
                        -args.vio_vel_bound_mps, args.vio_vel_bound_mps)
                    e_xy = e_p[:, :2] + e_v[:, :2] * dt
                    e_xy = e_xy * (args.vio_pos_cap_m / e_xy.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
                    e_z = alpha * e_p[:, 2:] + max(args.pos_noise_z_m, 0.0) * math.sqrt(1 - alpha * alpha) * torch.randn_like(e_p[:, 2:])
                    e_p = torch.cat([e_xy, e_z], dim=-1)
                else:
                    sig_v = args.vel_noise_mps * math.sqrt(1 - alpha * alpha)
                    e_v = alpha * e_v + sig_v * torch.randn_like(e_v)
                    sig_p = args.pos_noise_m * math.sqrt(1 - alpha * alpha)
                    e_p = alpha * e_p + sig_p * sig_axes * torch.randn_like(e_p)
                if args.fix_radius_m > 0:
                    tgt = cmd.next_gate_idx.long().clamp(0, ng - 1)
                    gc = torch.tensor(gpos, dtype=torch.float32, device=dev)[tgt]
                    gnn = torch.tensor(gn, dtype=torch.float32, device=dev)[tgt]
                    rel = gc - p_true
                    ahead = (rel * gnn).sum(-1) > 0.3
                    close = (rel.norm(dim=-1) < args.fix_radius_m) & (rel.norm(dim=-1) >= args.fix_min_range_m)
                    now = step * dt
                    fix = ahead & close & (now - last_fix >= 1.0 / 30.0)
                    if args.fix_only_gates:
                        fix = fix & torch.isin(tgt, torch.tensor([int(g) for g in args.fix_only_gates.split(",") if g.strip()], device=dev))
                    if args.fix_view_cone:
                        seen = fix_in_view(gc, gnn, p_true, robot.data.root_quat_w)
                        vc_counts[0] += int((ahead & close).sum())
                        vc_counts[1] += int((ahead & close & seen).sum())
                        fix = fix & seen
                        if args.fix_view_gates > 1:
                            any_seen = torch.zeros_like(fix)
                            for kk in range(args.fix_view_gates):
                                tk = (tgt + kk).clamp(max=ng - 1)
                                gck, gnk = gpos_t[tk], gn_t[tk]
                                relk = gck - p_true
                                okk = ((relk * gnk).sum(-1) > 0.3) & (relk.norm(dim=-1) < args.fix_radius_m) & (
                                    relk.norm(dim=-1) >= args.fix_min_range_m)
                                any_seen = any_seen | (okk & fix_in_view(gck, gnk, p_true, robot.data.root_quat_w))
                            vc_counts[1] += int((any_seen & ~seen).sum())
                            fix = any_seen & (now - last_fix >= 1.0 / 30.0)
                    if fix_errors is not None:
                        e_meas, got = fix_errors.measure(fix, rel, now, robot.data.root_quat_w)
                        if args.fix_innovation_gate_m > 0:
                            gated = got & ((e_meas - e_p).norm(dim=-1) > args.fix_innovation_gate_m)
                            fix_errors.gated += int(gated.sum())
                            got = got & ~gated
                        e_p = torch.where(got.unsqueeze(-1), (1.0 - args.fix_gain) * e_p + args.fix_gain * e_meas, e_p)
                        if args.drift_model == "vio":
                            e_v = torch.where(got.unsqueeze(-1), args.vio_fix_vel_frac * e_v, e_v)
                    else:
                        noise_scale = args.fix_gain if args.fix_filter else 1.0
                        e_p = torch.where(fix.unsqueeze(-1),
                                          (1.0 - args.fix_gain) * e_p + noise_scale * args.fix_residual_m * torch.randn_like(e_p), e_p)
                        if args.drift_model == "vio":
                            e_v = torch.where(fix.unsqueeze(-1), args.vio_fix_vel_frac * e_v, e_v)
                    last_fix = torch.where(fix, torch.full_like(last_fix, now), last_fix)
            if live_fixes is not None:
                # the deployed perception corrects the drifting estimate; truth only enters as the error-state bookkeeping
                meas, got = live_fixes.measure(live, p_true + e_p, mu.quat_mul(robot.data.root_quat_w, q_att), p_true)  # fixes solved with the estimated attitude
                if args.fix_innovation_gate_m > 0:
                    gated = got & ((meas - (live_fixes.ref_true + e_p)).norm(dim=-1) > args.fix_innovation_gate_m)
                    live_fixes.stats["gated"] += int(gated.sum())
                    got = got & ~gated
                g_fix = (args.fix_gain * live_fixes.weight).unsqueeze(-1)
                e_p = torch.where(got.unsqueeze(-1), (1.0 - g_fix) * e_p + g_fix * (meas - live_fixes.ref_true), e_p)
                if args.drift_model == "vio":
                    # a down-weighted fix corrects the velocity error proportionally less
                    v_frac = (1.0 - live_fixes.weight * (1.0 - args.vio_fix_vel_frac)).unsqueeze(-1)
                    e_v = torch.where(got.unsqueeze(-1), v_frac * e_v, e_v)
            if step % decim == 0:
                # the state the flight computer has at this tick: sampled at ctrl_hz and state_delay_ms old
                p, vel, q, omega_meas = hist[0]
                if args.att_noise_deg > 0:
                    sig = math.radians(args.att_noise_deg)
                    e_att = (a_att * e_att + math.sqrt(1 - a_att * a_att) * sig * torch.randn_like(e_att)).clamp(
                        -math.radians(args.att_noise_bound_deg), math.radians(args.att_noise_bound_deg))
                    dq = torch.cat([torch.ones(N, 1, device=dev), 0.5 * e_att], dim=-1)
                    q_att = dq / dq.norm(dim=-1, keepdim=True)
                    q = mu.quat_mul(q, q_att)
                if args.gyro_noise_rps > 0:
                    omega_meas = omega_meas + args.gyro_noise_rps * torch.randn_like(omega_meas)
                R = mu.matrix_from_quat(q)
                zb = R[:, :, 2]
                # acceleration over the last control period (the IMU's specific force plus gravity) against the thrust model
                a_meas = (vel - v_prev) / dt_c + (args.acc_noise_mps2 * torch.randn_like(vel) if args.acc_noise_mps2 > 0 else 0.0)
                sf_meas = ((a_meas + G * zhat) * zb_prev).sum(-1) / G
                if args.dob_tau_s > 0 and step > 0:
                    a_model = (tw_lag * G).unsqueeze(-1) * zb_prev - G * zhat
                    d_new = (d_hat + k_dob * ((a_meas - a_model) - d_hat)).clamp(-args.dob_max, args.dob_max)
                    # a clamped rotor breaks the thrust model for that step: hold the estimate
                    d_hat = torch.where(clamp_prev.unsqueeze(-1), d_hat, d_new)
                v_prev = vel.clone(); zb_prev = zb.clone()
                pe, ve = p + e_p, vel + e_v
                # progress along the path (monotone window search); hover at the start point first
                cand = (idx.unsqueeze(1) + win.unsqueeze(0)).clamp(0, M - 1)
                dist = (Pt[cand] - pe.unsqueeze(1)).norm(dim=-1)
                idx = torch.maximum(idx, cand.gather(1, dist.argmin(dim=1, keepdim=True)).squeeze(1))
                holding = steps < hold_steps
                idx = torch.where(holding, torch.zeros_like(idx), idx)
                if yaw_wait is not None:
                    lead = (idx + torch.round(args.lead * wait_fac).long()).clamp(max=M - 1)
                else:
                    lead = (idx + args.lead).clamp(max=M - 1)
                p_ref, t_ref, v_ref_s = Pt[lead], Tt[lead], Vt[lead]
                if yaw_wait is not None:
                    v_ref_s = v_ref_s * wait_fac
                ahead_i = (idx + 20).clamp(max=M - 1)
                v_ref = t_ref * v_ref_s.unsqueeze(-1)
                ds = (St[ahead_i] - St[idx]).clamp_min(1e-3).unsqueeze(-1)
                a_ff = (Tt[ahead_i] * Vt[ahead_i].unsqueeze(-1) - Tt[idx] * Vt[idx].unsqueeze(-1)) / ds * Vt[idx].unsqueeze(-1)
                if yaw_wait is not None:
                    a_ff = a_ff * (wait_fac * wait_fac).unsqueeze(-1)
                hold3 = holding.unsqueeze(-1)
                p_ref = torch.where(hold3, Pt[0].expand_as(p_ref), p_ref)
                v_ref = torch.where(hold3, torch.zeros_like(v_ref), v_ref)
                a_ff = torch.where(hold3, torch.zeros_like(a_ff), a_ff)
                e_pos = p_ref - pe
                ez_int = (ez_int + e_pos[:, 2] * dt_c).clamp(-2.0, 2.0)
                a_cmd = args.kp * e_pos + args.kd * (v_ref - ve) + a_ff - d_hat
                if args.max_speed > 0:
                    # failure traces: frame strikes came at 2.5-3.2 m/s on a 1.2 m/s plan, 0.6-0.8 m off the gate centre;
                    # above the cap, remove the command component along the velocity that would add more speed
                    spd = ve.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    vhat = ve / spd
                    along = (a_cmd * vhat).sum(-1, keepdim=True)
                    a_cmd = torch.where((spd > args.max_speed) & (along > 0), a_cmd - along * vhat, a_cmd)
                a_cmd[:, 2] += args.ki_z * ez_int
                a_h = a_cmd[:, :2].norm(dim=-1).clamp_min(1e-6)
                a_h_max = 6.0
                a_cmd[:, :2] *= (a_h_max / a_h).clamp(max=1.0).unsqueeze(-1)
                a_cmd[:, 2] = a_cmd[:, 2].clamp(-4.0, 6.0)
                f = a_cmd + G * zhat
                # tilt limit
                tilt_max = math.radians(args.max_tilt_deg)
                fh = f[:, :2].norm(dim=-1).clamp_min(1e-6)
                fz = f[:, 2].clamp_min(0.3 * G)
                scale = (fz * math.tan(tilt_max) / fh).clamp(max=1.0)
                f = torch.cat([f[:, :2] * scale.unsqueeze(-1), fz.unsqueeze(-1)], dim=-1)
                z_des = f / f.norm(dim=-1, keepdim=True)
                tw = (f * zb).sum(-1) / G
                # yaw: along the path, held when the path is near-vertical
                th = t_ref[:, :2]
                hn = th.norm(dim=-1)
                yaw_path = torch.atan2(th[:, 1], th[:, 0])
                yaw_hold = torch.where(hn > 0.3, yaw_path, yaw_hold)
                if args.gaze_m > 0:
                    # gaze: look at the target gate from the estimate (translation is controlled apart from the heading, so
                    # the drone may fly sideways); along the gate's normal once close, so it passes facing through
                    tg = cmd.next_gate_idx.long().clamp(0, ng - 1)
                    gpt, gnt = gpos_t[tg], gn_t[tg]
                    dxy = gpt[:, :2] - pe[:, :2]
                    yaw_g = torch.where(dxy.norm(dim=-1) < args.gaze_normal_m, torch.atan2(gnt[:, 1], gnt[:, 0]),
                                        torch.atan2(dxy[:, 1], dxy[:, 0]))
                    use = ((gpt - pe).norm(dim=-1) < args.gaze_m) & (((gpt - pe) * gnt).sum(-1) > 0.0) & ~holding
                    yaw_hold = torch.where(use, yaw_g, yaw_hold)
                # Tilt and heading are controlled separately. The full SO(3) attitude error degrades far from the desired
                # attitude and turns roll/pitch corrections the wrong way when the heading is ~180 deg off, which the stacked
                # gate turnaround causes (v3 slid 0.6 m sideways into the upper gate's post). Tilt rotates zb onto z_des; a
                # slow separate loop turns the heading, since yaw torque is the costliest request this airframe makes.
                e_tilt_b = (R.transpose(1, 2) @ torch.linalg.cross(zb, z_des, dim=-1).unsqueeze(-1)).squeeze(-1)
                xb = R[:, :, 0]
                yaw_now = torch.atan2(xb[:, 1], xb[:, 0])
                e_yaw = torch.atan2(torch.sin(yaw_hold - yaw_now), torch.cos(yaw_hold - yaw_now))
                if yaw_wait is not None:
                    a0, a1, smin = yaw_wait
                    f_new = (1.0 - (torch.rad2deg(e_yaw.abs()) - a0) / (a1 - a0)).clamp(smin, 1.0)
                    near_w = use & ((gpt - pe).norm(dim=-1) < args.yaw_wait_range_m) if args.gaze_m > 0 else torch.zeros_like(holding)
                    wait_fac = torch.where(near_w, f_new, torch.ones_like(f_new))
                    wait_steps += (wait_fac < 0.99).float() * live.float()
                w_cmd = torch.stack([args.k_att * e_tilt_b[:, 0], args.k_att * e_tilt_b[:, 1],
                                     (args.k_yaw * e_yaw).clamp(-args.max_yaw_rate, args.max_yaw_rate)], dim=-1)
                w_cmd = torch.maximum(torch.minimum(w_cmd, 0.95 * wmax), -0.95 * wmax)
                s_y = torch.ones(N, device=dev)
                if not args.no_premix:
                    # The plant's rate loop turns the rate error into torque, allocates it to the rotors and clamps each rotor
                    # to [0, max]: a torque request that needs a negative rotor thrust therefore ADDS collective (v2 climbed to
                    # 24 m commanding 0.6 g). Yaw is the costliest (its reactive-torque arm is tiny). Predict the split and
                    # shrink yaw first, then roll/pitch, so every rotor stays in range and the collective is what was asked.
                    gain = act._rate_poles * act._gain_scale
                    if args.rate_observer_tau_s > 0:
                        # the plant tracks the commanded rate through a first-order loop with these poles: predict from the
                        # command, correct slowly toward the gyro, so gyro noise is not fed back into the next command
                        g_t = torch.as_tensor(gain, device=dev, dtype=torch.float32)
                        omega_hat = omega_hat + (1.0 - torch.exp(-g_t * dt_c)) * (w_sent_prev - omega_hat)
                        omega_hat = omega_hat + (dt_c / max(args.rate_observer_tau_s, dt_c)) * (omega_meas - omega_hat)
                        omega = omega_hat
                    else:
                        omega = omega_meas
                    acc_req = (gain * (w_cmd - omega)).clamp(-act._acc_caps, act._acc_caps)
                    tau = act._inertia_diag * acc_req * act._torque_scale
                    zero1 = torch.zeros(N, 1, device=dev)
                    T_n = (tw.clamp(0.05, 0.95 * t2w_cap) * act._weight).unsqueeze(-1)
                    Ainv_t = act._alloc_inv.T
                    f_T = torch.cat([T_n, zero1, zero1, zero1], -1) @ Ainv_t
                    f_rp = torch.cat([zero1, tau[:, 0:1], tau[:, 1:2], zero1], -1) @ Ainv_t
                    f_yw = torch.cat([zero1, zero1, zero1, tau[:, 2:3]], -1) @ Ainv_t
                    hi = 0.97 * act._f_rotor_max_0 * act._thrust_scale
                    lo = torch.full_like(hi, 0.03 * act._weight / 4.0)
                    s_rp = max_scale(f_T, f_rp, lo, hi)
                    s_y = max_scale(f_T + s_rp.unsqueeze(-1) * f_rp, f_yw, lo, hi)
                    acc_new = acc_req * torch.stack([s_rp, s_rp, s_y], dim=-1)
                    w_cmd = omega + acc_new / gain.clamp_min(1e-6)
                    w_cmd = torch.maximum(torch.minimum(w_cmd, 0.95 * wmax), -0.95 * wmax)
                    w_sent_prev = w_cmd.clone()
                a4 = 2.0 * thrust_u(tw) - 1.0
                tw_lag = tw_lag + k_lag * (tw.clamp(0.05, 0.95 * t2w_cap) - tw_lag)
                actions = invert_squash(torch.cat([w_cmd / wmax, a4.unsqueeze(-1)], dim=-1))
            # bookkeeping before the step (the env resets finished envs inside step)
            fm_pos = torch.where(live.unsqueeze(-1), p_true, fm_pos); fm_vel = torch.where(live.unsqueeze(-1), vel_true, fm_vel)
            fm_tgt = torch.where(live, cmd.next_gate_idx.long(), fm_tgt)
            tgt_before = cmd.next_gate_idx.long().clone()
            gate_w = cmd.next_gate_w.clone()
            track_err.append(float((e_pos.norm(dim=-1)[live]).mean()) if bool(live.any()) else 0.0)
            if args.trajectory_out and bool(live[0]):
                traj["pos"].append(p_true[0].cpu().numpy()); traj["ref"].append(p_ref[0].cpu().numpy()); traj["gates"].append(int(cmd.gates_passed_count[0]))
                traj["tw_cmd"].append(float(tw[0])); traj["tw_model"].append(float(tw_lag[0]))
                traj["sf_meas"].append(float(sf_meas[0])); traj["dhat"].append(d_hat[0].cpu().numpy())
                traj["clamp"].append(bool(clamp_prev[0])); traj["s_yaw"].append(float(s_y[0]))
                traj["quat"].append(robot.data.root_quat_w[0].cpu().numpy()); traj["yaw_cmd"].append(float(yaw_hold[0]))
                traj["tgt"].append(int(cmd.next_gate_idx[0])); traj["t"].append(float(steps[0]) * dt)
            if args.est_log and step % max(1, int(round(0.1 / dt))) == 0:
                est_rows["t"].append((steps.float() * dt).cpu().numpy()); est_rows["live"].append(live.cpu().numpy())
                est_rows["pos"].append(p_true.cpu().numpy()); est_rows["e_p"].append(e_p.cpu().numpy())
                est_rows["e_v"].append(e_v.cpu().numpy() if torch.is_tensor(e_v) else np.zeros((N, 3)))
                est_rows["tgt"].append(cmd.next_gate_idx.cpu().numpy()); est_rows["idx"].append(idx.cpu().numpy())
                est_rows["fix"].append(got.cpu().numpy() if live_fixes is not None else np.zeros(N, bool))
                est_rows["wait"].append(wait_fac.cpu().numpy())
            if args.bc_dump and step % max(1, args.bc_every) == 0 and bool(live.any()):
                ids = torch.nonzero(live, as_tuple=False).flatten()
                bc_rows["obs"].append(obs_cur["policy"][ids].cpu().numpy().astype(np.float32))
                bc_rows["critic"].append(obs_cur["critic"][ids].cpu().numpy().astype(np.float32))
                bc_rows["act"].append(actions[ids].cpu().numpy().astype(np.float32))
                bc_rows["env"].append(ids.cpu().numpy().astype(np.int16))
                bc_rows["tgt"].append(cmd.next_gate_idx[ids].cpu().numpy().astype(np.int16))
                bc_rows["dhat"].append(d_hat[ids].cpu().numpy().astype(np.float32))       # the pilot's hidden state
                bc_rows["tw_model"].append(tw_lag[ids].cpu().numpy().astype(np.float32))
            exec_actions = actions
            if learner is not None:
                a_pol = learner((obs_cur["policy"] - l_mean) / (l_std + 1e-2)).clamp(-1.0, 1.0)
                if step % decim == 0:
                    use_pilot = torch.rand(N, device=dev) < args.dagger_beta
                exec_actions = torch.where(use_pilot.unsqueeze(-1), actions, a_pol)
                dag_err += ((a_pol - actions).abs() * live.unsqueeze(-1).float()).sum(0); dag_n += int(live.sum())
                if step % decim == 0:
                    # the pilot's thrust model (disturbance observer) follows the collective actually flown
                    x4 = exec_actions[:, 3]
                    ue = (((1 - blend) * x4 + blend * torch.tanh(x4) + 1.0) / 2.0).clamp(0.0, 1.0)
                    tw_e = (c0 + c1 * ue + c2 * ue * ue).clamp(0.05, 0.95 * t2w_cap)
                    tw_lag = tw_lag_prev + k_lag * (tw_e - tw_lag_prev)
            if args.bc_action_noise > 0:
                if dart_sig is None:
                    dart_sig = torch.rand(N, 1, device=dev) * args.bc_action_noise
                    dart_n = torch.zeros_like(actions)
                a_d = math.exp(-dt / max(args.bc_noise_tau_s, dt))
                dart_n = a_d * dart_n + math.sqrt(1 - a_d * a_d) * torch.randn_like(dart_n)
                # rates take the full noise; the collective (4th) is ~20x less spread in the pilot's actions
                dart_dim = torch.tensor([1.0, 1.0, 1.0, 0.1], device=dev)
                obs_cur, _, term, trunc, _ = env.step(exec_actions + dart_sig * dart_n * dart_dim)
            else:
                obs_cur, _, term, trunc, _ = env.step(exec_actions)
            dones = (term | trunc).bool()
            rc = act._rotor_thrusts_cmd
            clamp_prev = ((rc <= 1e-6) | (rc >= act._f_rotor_max_0 * act._thrust_scale * (1 - 1e-4))).any(dim=-1)
            clamp_steps += (clamp_prev & live).float(); live_steps += live.float()
            p_after = robot.data.root_pos_w - org
            passed = cmd.gates_passed_count.long()
            credited = live & (cmd.next_gate_idx.long() != tgt_before) & ~dones
            if bool(credited.any()):
                inv = mu.quat_inv(gate_w[credited, 3:7])
                loc = mu.quat_apply(inv, (p_after[credited] + org[credited]) - gate_w[credited, :3])
                half = torch.full((int(credited.sum()),), 0.75, device=dev)
                clear_margin.extend((half - torch.maximum(loc[:, 1].abs(), loc[:, 2].abs())).cpu().tolist())
            for i, name in enumerate(term_names, start=1):
                fired = live & u.termination_manager.get_term(name) & (cause == 0)
                cause = torch.where(fired, torch.full_like(cause, i), cause)
            newly = live & (finish < 0) & (passed >= ng)
            finish = torch.where(newly, steps + 1, finish)
            gates = torch.where(live, torch.maximum(gates, passed), gates)
            fm_step = torch.where(live & dones & (fm_step < 0), steps, fm_step)
            steps = torch.where(live, steps + 1, steps)
            # an env that reset restarts its path progress (it is not flown again: it is settled)
            settled |= dones
            if gpn_dump is not None:
                gpn_dump.update(~settled)
            if yolo_dump is not None:
                yolo_dump.update(~settled)
            if video is not None:
                video.capture(step, ~settled, live_fixes)
            if pnp_probe is not None:
                pnp_probe.update(~settled)
            idx = torch.where(dones, torch.zeros_like(idx), idx)
            if bool(settled.all()):
                break

    g = gates.cpu()
    fin = finish[finish >= 0].float().cpu() * dt
    survival = [float((g >= k).float().mean()) for k in range(ng + 1)]
    tf = {name: float((cause.cpu() == i).float().mean()) for i, name in enumerate(term_names, start=1)}
    cm = np.asarray(clear_margin) if clear_margin else np.zeros(1)
    res = {
        "controller": "learning-free path tracker", "task": args.task, "attempts": N, "seed": args.seed,
        "params": {k: getattr(args, k) for k in ("cruise", "gate_speed", "turn_speed", "approach_m", "frame_half_m", "frame_margin_m", "detour_clear_m", "acc", "acc_lat", "kp", "kd",
                                                 "ki_z", "k_att", "k_yaw", "max_tilt_deg", "lead", "hold_s", "dob_tau_s", "dob_max",
                                                 "motor_tau_s", "max_yaw_rate", "no_premix", "leg_alt_m", "pos_noise_m", "pos_noise_z_m", "noise_tau_s", "vel_noise_mps",
                                                 "fix_radius_m", "fix_residual_m", "fix_gain", "fix_filter", "fix_error_table", "fix_error_solver", "fix_detect_json",
                                                 "fix_innovation_gate_m", "live_fixes", "live_fix_solver", "live_fix_gates", "live_fix_ratio",
                                                 "live_fix_range_m", "live_fix_oracle_assoc", "live_fix_quality", "live_fix_ahead_m",
                                                 "live_fix_min_range_m", "live_fix_edge_px", "live_fix_max_reproj_px", "live_fix_soft_reproj_px", "live_fix_ratio_grow", "live_fix_ratio_delay_s", "live_fix_ratio_max", "live_fix_lag_steps", "att_noise_deg", "att_noise_bound_deg", "att_noise_tau_s", "gyro_noise_rps", "acc_noise_mps2", "rate_observer_tau_s", "level_approach_m", "level_turn_m", "level_climb_k", "level_max_m", "turn_out_m", "turn_z_frac", "yaw_wait", "yaw_wait_range_m",
                                                 "live_fix_exclude_gates", "live_detector", "gatenet_model", "gatenet_thresh", "fix_only_gates", "fix_view_cone", "fix_view_margin_px", "fix_view_gates", "gaze_m", "gaze_normal_m", "fix_min_range_m", "drift_model", "vio_vel_tau_s", "vio_vel_bound_mps", "vio_pos_cap_m",
                                                 "vio_fix_vel_frac", "max_speed", "episode_s", "stall_s", "ctrl_hz", "state_delay_ms")},
        "path_length_m": lap_len, "planned_time_s": t_plan, "path_repairs": len(repairs),
        "mean_gates": float(g.float().mean()), "median_gates": int(g.median()), "best_gates": int(g.max()),
        "frac_complete": float((finish >= 0).float().mean()), "finishers": int((finish >= 0).sum()),
        "best_lap_s": float(fin.min()) if len(fin) else None, "mean_lap_s": float(fin.mean()) if len(fin) else None,
        "termination_fraction": tf, "survival": [round(x, 4) for x in survival],
        "opening_clearance_m": {"n": int(len(clear_margin)), "min": float(cm.min()), "p05": float(np.percentile(cm, 5)),
                                "median": float(np.median(cm))},
        "mean_tracking_error_m": float(np.mean(track_err)) if track_err else None,
        "rotor_clamp_frac": float(clamp_steps.sum() / live_steps.sum().clamp_min(1.0)),
        "yaw_wait_frac": float(wait_steps.sum() / live_steps.sum().clamp_min(1.0)) * (decim if yaw_wait is not None else 0),
        "fix_measured": ({"accepted": fix_errors.accepted, "dropped": fix_errors.dropped, "gated": fix_errors.gated}
                         if fix_errors is not None else None),
        "live_fixes": ({**live_fixes.stats,
                        "fix_err_median_m": float(np.median(live_fixes.err_log)) if live_fixes.err_log else None,
                        "fix_err_p90_m": float(np.percentile(live_fixes.err_log, 90)) if live_fixes.err_log else None}
                       if live_fixes is not None else None),
    }
    print("PILOT_JSON " + json.dumps(res), flush=True)
    print(f"[pilot] completion {100*res['frac_complete']:.1f}%  gates {res['mean_gates']:.2f}/{ng}  best lap {res['best_lap_s']}  "
          f"clearance min {res['opening_clearance_m']['min']:.2f} m p05 {res['opening_clearance_m']['p05']:.2f} m  "
          f"track err {res['mean_tracking_error_m']:.2f} m  rotor clamp {100 * res['rotor_clamp_frac']:.1f}%  terms {tf}", flush=True)
    if args.fix_view_cone:
        print(f"[pilot] synthetic fix view cone: target in range {vc_counts[0]} drone-steps, in view {vc_counts[1]}"
              f" ({vc_counts[1] / max(vc_counts[0], 1):.0%})", flush=True)
    if yaw_wait is not None:
        print(f"[pilot] yaw wait active {100 * res['yaw_wait_frac']:.1f}% of flight time", flush=True)
    if res["live_fixes"]:
        print(f"[pilot] live fixes {res['live_fixes']}", flush=True)
    if live_fixes is not None:
        try:
            live_fixes.report_gates()
        except Exception as ex:
            print(f"[pilot] per-gate fix report failed: {ex!r}", flush=True)
    if video is not None:
        video.close()
    if yolo_dump is not None:
        yolo_dump.close()
    if live_fixes is not None and args.live_fix_dump:
        try:
            live_fixes.save(args.live_fix_dump)
        except Exception as ex:
            print(f"[pilot] live fix dump not saved: {ex!r}", flush=True)
    if args.json_out:
        json.dump(res, open(args.json_out, "w"), indent=1)
    if args.failure_map:
        recs = []
        for e in range(N):
            c = int(cause[e])
            recs.append({"env": e, "gates": int(g[e]), "target": int(fm_tgt[e]), "cause": term_names[c - 1] if c > 0 else "none",
                         "t_s": round(float(fm_step[e]) * dt, 2) if int(fm_step[e]) >= 0 else None,
                         "pos": [round(float(x), 2) for x in fm_pos[e].cpu()], "vel": [round(float(x), 2) for x in fm_vel[e].cpu()]})
        json.dump({"task": args.task, "num_gates": ng, "records": recs}, open(args.failure_map, "w"))
    if learner is not None:
        print(f"[pilot] DAgger: mean |policy - pilot| action per dim {(dag_err / max(dag_n, 1)).cpu().numpy().round(4)} over {dag_n} drone-steps", flush=True)
    if args.bc_dump and bc_rows["obs"]:
        done_env = np.array([bool(int(g[e]) >= ng) for e in range(N)])
        cat = {k: np.concatenate(v) for k, v in bc_rows.items()}
        cat["completed"] = done_env[cat["env"].astype(int)]
        names = {grp: list(u.observation_manager.active_terms[grp]) for grp in ("policy", "critic")}
        np.savez(args.bc_dump, **cat, term_names=np.array(json.dumps(names)))
        print(f"[pilot] bc dump: {len(cat['obs'])} samples, obs {cat['obs'].shape[1]}, critic {cat['critic'].shape[1]}, "
              f"{int(cat['completed'].mean() * 100)}% from drones that finished -> {args.bc_dump}", flush=True)
    if args.est_log and est_rows["t"]:
        np.savez_compressed(args.est_log, **{k: np.asarray(v) for k, v in est_rows.items()}, path=path, gpos=gpos, gn=gn)
        print(f"[pilot] estimate log: {len(est_rows['t'])} rows x {N} drones -> {args.est_log}", flush=True)
    if args.trajectory_out and traj["pos"]:
        np.savez_compressed(args.trajectory_out, pos=np.asarray(traj["pos"]), ref=np.asarray(traj["ref"]), gates=np.asarray(traj["gates"]),
                            path=path, speed=v, tw_cmd=np.asarray(traj["tw_cmd"]), tw_model=np.asarray(traj["tw_model"]),
                            sf_meas=np.asarray(traj["sf_meas"]), dhat=np.asarray(traj["dhat"]),
                            clamp=np.asarray(traj["clamp"]), s_yaw=np.asarray(traj["s_yaw"]), quat=np.asarray(traj["quat"]),
                            yaw_cmd=np.asarray(traj["yaw_cmd"]), tgt=np.asarray(traj["tgt"]), t=np.asarray(traj["t"]),
                            gpos=gpos, gn=gn)
    if gpn_dump is not None:
        gpn_dump.close()
    if pnp_probe is not None:
        pnp_probe.close()
    env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)          # the simulator app hangs on close after an error with cameras up: leave hard
    app.close()
