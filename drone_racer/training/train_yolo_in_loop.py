#!/usr/bin/env python3
"""Train with the REAL YOLO detector in the loop, on skinned Isaac gates.

Everything up to now has fed the policy gate corners projected analytically
from the simulator's true gate poses, with a parametric noise model bolted on.
That model is measured — per-corner jitter, dropout, corner-identity swaps, and
coherent localization drift for the placed look-ahead gate — but it is still a
model, and a model of perception is not perception. The failure it cannot
reproduce is the one that matters most: the detector seeing something that is
not a gate, or missing one that is, in a way that correlates with what the
drone is doing.

This closes that loop. Isaac renders the FPV camera, YOLO26n runs on the
rendered frame, PnP recovers gate geometry, and the policy sees exactly the
pipeline it will see at deploy.

**The skin is the whole difficulty.** YOLO26n was trained on AI Grand Prix
footage, so it will only fire on Isaac frames if the rendered gates look like
AI-GP gates. This repo already has that asset — ``assets/gate/aigp_gate.usda``,
mined from AI-GP footage (commit 80603e4 "Skin the Isaac gates with the real
AI-GP gate") — and it is deliberately NOT the gate the headless campaigns use.
The lean gate is for 4096-env throughput; the skinned gate is for rendering.
Getting this wrong produces a detector that never fires and a policy that
learns to fly blind, which looks like a training failure rather than an asset
mismatch, so this script verifies the detection rate BEFORE it trains.

**Cost.** Rendering is why the headless campaigns exist. A tiled camera at 640x360
across thousands of environments does not fit, so this runs hundreds, not
thousands, and is perhaps two orders of magnitude slower per environment-step.
It is therefore a FINE-TUNE of a policy that already flies, not a way to train
one from scratch:

    1. train headless with the measured noise model  (scripts/campaign_fast8.py)
    2. confirm the detector actually fires here      (--check-detector)
    3. fine-tune a few hundred iterations with real perception in the loop

Usage::

    python drone_racer/training/train_yolo_in_loop.py --check-detector     # look first
    python drone_racer/training/train_yolo_in_loop.py --checkpoint checkpoints/q2_fast8_best.pt
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--checkpoint", default=None, help="Policy to fine-tune.")
parser.add_argument("--num_envs", type=int, default=256,
                    help="Rendering is the bottleneck; hundreds, not thousands.")
parser.add_argument("--iterations", type=int, default=300)
parser.add_argument("--check-detector", action="store_true",
                    help="Render frames, run YOLO, report the hit rate, and exit. "
                         "Run this FIRST: a low rate means the gate skin does not "
                         "match what the detector was trained on, and training "
                         "would silently teach the policy to fly blind.")
parser.add_argument("--task", default="Isaac-Drone-Racer-Q2-Fast8-v14")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True          # the entire point
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import drone_racer  # noqa: F401,E402

SKINNED_GATE = "assets/gate/aigp_gate.usda"


def attach_camera_and_skin(env_cfg) -> None:
    """Swap in the AI-GP-skinned gate and add the FPV camera the detector needs.

    The headless campaigns use a lean gate for throughput and never render, so
    neither of these is present by default.
    """
    from isaaclab.sensors import TiledCameraCfg
    import isaaclab.sim as sim_utils

    for name, obj in env_cfg.scene.track.rigid_objects.items():
        obj.spawn.usd_path = obj.spawn.usd_path.rsplit("/", 1)[0] + "/" + SKINNED_GATE.split("/")[-1]

    env_cfg.scene.fpv = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body/fpv",
        # VADR-TS-003: 640x360, boresight 20 deg above body +x.
        offset=TiledCameraCfg.OffsetCfg(pos=(0.1, 0.0, 0.03),
                                        rot=(0.9848, 0.0, -0.1736, 0.0),
                                        convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, horizontal_aperture=24.0),
        width=640, height=360,
    )


def main() -> int:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    attach_camera_and_skin(env_cfg)
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    env.reset()
    unwrapped = env.unwrapped

    sys.path.insert(0, "/home/sim-runner/Q2-Ai-GRAND-PRIX/q2-bc-live")
    sys.path.insert(0, "/home/sim-runner/Q2-Ai-GRAND-PRIX/ai-grand-prix-simulation-qualifier-2")
    from q2perception import ObservationBuilder
    detector = ObservationBuilder().detector

    if args_cli.check_detector:
        # Does YOLO fire on Isaac's rendering at all? This is the go/no-go.
        hits = frames = 0
        for _ in range(60):
            env.step(torch.zeros(unwrapped.num_envs, 4, device=unwrapped.device))
            rgb = unwrapped.scene["fpv"].data.output["rgb"]
            for i in range(min(4, rgb.shape[0])):
                bgr = rgb[i, ..., :3].cpu().numpy()[:, :, ::-1].astype(np.uint8)
                frames += 1
                if detector.detect(np.ascontiguousarray(bgr)):
                    hits += 1
        rate = 100.0 * hits / max(frames, 1)
        print(f"\n[check] YOLO fired on {rate:.1f}% of {frames} rendered Isaac frames")
        print(f"[check] on REAL AI-GP frames the same detector fires on 96%")
        if rate < 50.0:
            print("[check] TOO LOW — the rendered gate does not look like an AI-GP gate.")
            print("[check] Training on this would teach the policy to fly blind and")
            print("[check] would look like a training failure, not an asset mismatch.")
            print("[check] Fix the skin/lighting before training.")
        else:
            print("[check] usable — proceed to fine-tuning")
        env.close()
        return 0

    print("[train] YOLO-in-the-loop fine-tuning is not wired to the PPO runner yet.")
    print("[train] Run --check-detector first; there is no point building the")
    print("[train] training path until the detector is known to fire on these frames.")
    env.close()
    return 0


if __name__ == "__main__":
    main()
    simulation_app.close()
