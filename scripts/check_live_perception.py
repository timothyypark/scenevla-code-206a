#!/usr/bin/env python3
# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Go/no-go for live perception: fly the incumbent, render, run the real detector.

Two numbers decide whether live-perception training is worth building:

* **Fire rate** — does YOLO26 actually detect the AI-GP-skinned Isaac gates while
  the policy flies the course? A low rate means the rendered gate does not look
  like the footage the detector was trained on, and training against it would
  teach the policy to fly blind (an asset problem masquerading as a training one).
* **Throughput** — env-steps/s with the camera rendering and the detector running,
  against the ~130k/s headless baseline. This is what says whether the live loop
  is a fine-tune path (hundreds of iters) or eval-only.

The policy flies on the normal analytic observation here; the detector runs
alongside purely to be measured. Wiring the detector output *into* the
observation is the next step and is deliberately not done in this script.
"""

from __future__ import annotations

import argparse
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", default="Isaac-Drone-Racer-Q2-v12")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--warmup", type=int, default=40, help="Steps to skip before timing.")
parser.add_argument("--checkpoint", default="/home/richik.pal/Desktop/Richik/checkpoints_shared/model_3645.pt")
parser.add_argument("--model", default="/home/richik.pal/Desktop/Richik/aigp-q2-grantdev/models/yolo26n-pose-gate.pt")
parser.add_argument("--skin", default="aigp_gate.usda", help="Gate USD under assets/gate/.")
parser.add_argument("--detect-every", type=int, default=1, help="Run detector every k steps (deploy camera is ~30Hz vs 100Hz control -> 3).")
parser.add_argument("--conf", type=float, default=0.25)
parser.add_argument("--env-spacing", type=float, default=300.0,
                    help="Override env_spacing so cameras don't see other envs' geometry "
                         "(the course is ~200m; headless training uses 0.0).")
parser.add_argument("--keep-debug-vis", action="store_true",
                    help="Leave the command/collision debug markers in the render (default: off).")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import TiledCameraCfg  # noqa: E402

import drone_racer  # noqa: F401,E402
from drone_racer.perception import LiveGateDetector, LiveDetectorConfig  # noqa: E402


def attach_camera_and_skin(env_cfg, skin: str) -> None:
    for _name, obj in env_cfg.scene.track.rigid_objects.items():
        obj.spawn.usd_path = obj.spawn.usd_path.rsplit("/", 1)[0] + "/" + skin
    env_cfg.scene.fpv = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body/fpv",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.1, 0.0, 0.03),
                                        rot=(0.9848, 0.0, -0.1736, 0.0),
                                        convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, horizontal_aperture=24.0),
        width=640, height=360,
    )


def build_actor(state, device):
    """Reconstruct the feed-forward actor MLP from checkpoint tensor shapes."""
    idx = sorted(int(k.split(".")[1]) for k in state if k.startswith("actor.") and k.endswith(".weight"))
    mods = []
    for pos, i in enumerate(idx):
        w = state[f"actor.{i}.weight"]
        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(state[f"actor.{i}.bias"])
        mods.append(lin)
        if pos < len(idx) - 1:
            mods.append(torch.nn.ReLU())
    return torch.nn.Sequential(*mods).to(device).eval()


def main() -> int:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    attach_camera_and_skin(env_cfg, args_cli.skin)
    # Space envs so each FPV camera sees only its own course (headless training
    # overlaps them at spacing 0, which is invisible without a renderer).
    env_cfg.scene.env_spacing = args_cli.env_spacing
    if not args_cli.keep_debug_vis:
        # The command markers (goal/body-pose axes, gate frames) and the contact
        # markers are debug overlays that never appear in real FPV footage and
        # confuse the detector. Turn them off for a clean render.
        if hasattr(env_cfg.commands, "target"):
            env_cfg.commands.target.debug_vis = False
        if hasattr(env_cfg.scene, "collision_sensor"):
            env_cfg.scene.collision_sensor.debug_vis = False
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    dev = env.unwrapped.device

    ckpt = torch.load(args_cli.checkpoint, map_location=dev, weights_only=False)
    state = ckpt["model_state_dict"]
    actor = build_actor(state, dev)
    mean = state["actor_obs_normalizer._mean"].to(dev)
    std = state["actor_obs_normalizer._std"].to(dev)

    detector = LiveGateDetector(LiveDetectorConfig(model_path=args_cli.model, conf=args_cli.conf), device=dev)

    # Ground truth "is the target gate in frame": the analytic gate_corners_image
    # visibility flags already in the policy obs. Layout: gravity(3)|gyro(3)|vel(3)|
    # gate_uv(12)|next_gate_uv(12); gate_uv vis flags at 11,14,17,20.
    VIS_IDX = [11, 14, 17, 20]

    import os
    dump_dir = "/home/richik.pal/Desktop/Richik/logs/live_check_frames"
    os.makedirs(dump_dir, exist_ok=True)
    import cv2

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]

    t_sim = t_read = t_det = 0.0
    timed_steps = det_frames = det_hits = 0
    vis_frames = vis_hits = 0            # conditioned on any corner in frame
    full_frames = full_hits = 0          # conditioned on all 4 corners in frame
    per_step_hit_frac = []
    dumped = 0

    for step in range(args_cli.steps):
        with torch.no_grad():
            a = actor((obs - mean) / (std + 1e-2))
        t0 = time.time()
        obs_dict, _, term, trunc, _ = env.step(a)
        torch.cuda.synchronize()
        t1 = time.time()
        obs = obs_dict["policy"]
        vis_flags = obs[:, VIS_IDX] > 0.5
        analytic_vis = vis_flags.any(dim=1)        # any corner in frame (loose)
        analytic_full = vis_flags.all(dim=1)       # all 4 corners in frame (gate not clipping)

        rgb = env.unwrapped.scene["fpv"].data.output["rgb"]  # (B,H,W,C) uint8, GPU
        torch.cuda.synchronize()
        t2 = time.time()

        run_det = (step % args_cli.detect_every) == 0
        if run_det:
            corners, detected = detector.detect(rgb)
            torch.cuda.synchronize()
        t3 = time.time()

        if step >= args_cli.warmup:
            t_sim += t1 - t0
            t_read += t2 - t1
            timed_steps += 1
            if run_det:
                t_det += t3 - t2
                n = detected.shape[0]
                det_frames += n
                det_hits += int(detected.sum())
                per_step_hit_frac.append(float(detected.float().mean()))
                vis_frames += int(analytic_vis.sum())
                vis_hits += int((detected & analytic_vis).sum())
                full_frames += int(analytic_full.sum())
                full_hits += int((detected & analytic_full).sum())
                # Dump a few frames where the analytic gate IS in frame, to eyeball.
                if dumped < 8:
                    idxs = torch.nonzero(analytic_vis, as_tuple=False).flatten()
                    for j in idxs.tolist():
                        if dumped >= 8:
                            break
                        img = rgb[j, ..., :3].cpu().numpy()[:, :, ::-1]  # RGB->BGR for cv2
                        tag = "HIT" if bool(detected[j]) else "MISS"
                        cv2.imwrite(f"{dump_dir}/s{step}_e{j}_{tag}.png", img)
                        dumped += 1

    fire = 100.0 * det_hits / max(det_frames, 1)
    cond_fire = 100.0 * vis_hits / max(vis_frames, 1)
    full_fire = 100.0 * full_hits / max(full_frames, 1)
    ts = max(timed_steps, 1)
    ms_sim = 1e3 * t_sim / ts
    ms_read = 1e3 * t_read / ts
    ndet = max(len([1 for s in range(args_cli.warmup, args_cli.steps) if s % args_cli.detect_every == 0]), 1)
    ms_det = 1e3 * t_det / ndet
    step_ms = ms_sim + ms_read + (ms_det / args_cli.detect_every)
    eff_fps = 1e3 / step_ms * args_cli.num_envs

    print("\n================ LIVE PERCEPTION CHECK ================")
    print(f"task={args_cli.task}  skin={args_cli.skin}  num_envs={args_cli.num_envs}")
    print(f"detector fired on {fire:.1f}% of ALL {det_frames} frames (many have no gate in view)")
    print(f"detector fired on {cond_fire:.1f}% of {vis_frames} frames with ANY corner in frame "
          f"(includes point-blank/clipping gates the detector should miss)")
    print(f"detector fired on {full_fire:.1f}% of {full_frames} frames with ALL 4 corners in frame "
          f"<-- THE fire rate (gate fully framed)  (real AI-GP frames: ~96%)")
    print(f"dumped {dumped} visible-gate frames to {dump_dir}")
    if per_step_hit_frac:
        arr = np.array(per_step_hit_frac)
        print(f"per-step fraction of envs seeing a gate: mean {arr.mean():.2f}  "
              f"min {arr.min():.2f}  max {arr.max():.2f}")
    print("--- per-step wall time (rendering ON) ---")
    print(f"  sim.step + render : {ms_sim:6.1f} ms")
    print(f"  camera read       : {ms_read:6.1f} ms")
    print(f"  YOLO detect (batch {args_cli.num_envs}): {ms_det:6.1f} ms  every {args_cli.detect_every} step(s)")
    print(f"  => {step_ms:.1f} ms/step  ~= {eff_fps:,.0f} env-steps/s  (headless baseline ~130,000)")
    print(f"  slowdown vs headless: {130000/max(eff_fps,1):.0f}x")
    if full_fire < 50.0:
        print("VERDICT: skin mismatch — detector rarely fires on fully-framed gates. "
              "Fix skin/lighting before training.")
    else:
        print("VERDICT: detector fires on fully-framed gates. Live perception is viable; "
              "close-range/clipping misses are the real sensor failure mode to train through.")
    print("======================================================")
    env.close()
    return 0


if __name__ == "__main__":
    main()
    simulation_app.close()
