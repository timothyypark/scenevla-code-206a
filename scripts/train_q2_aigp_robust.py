#!/usr/bin/env python3
"""Continue the proven Fast8 PPO as a deeper AIGP-robust policy."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess


REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO / "vendor/env_isaaclab5/bin/python"
TASK = "Isaac-Drone-Racer-Q2-AIGP-Robust-v1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=REPO / "checkpoints/q2_fast8_best.pt")
    # Isaac Sim 5.1 GPU PhysX requires compute capability >= 7.0. On this host
    # GPU 0 is the A6000; GPU 1 is a Pascal 1080 Ti and cannot run the task.
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--run-name", default="aigp_robust_4x512_stage1")
    parser.add_argument("--logger", choices=("tensorboard", "wandb"), default="tensorboard")
    args = parser.parse_args()

    assert args.run_name and "/" not in args.run_name
    run_artifacts = REPO / "outputs" / args.run_name
    run_artifacts.mkdir(parents=True, exist_ok=False)
    expanded = run_artifacts / "q2_aigp_robust_4x512_seed.pt"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu), "OMNI_KIT_ACCEPT_EULA": "YES"}
    subprocess.run(
        [str(PYTHON), "scripts/expand_fast8_checkpoint.py", str(args.checkpoint), str(expanded)],
        cwd=REPO,
        env=env,
        check=True,
    )
    command = [
        str(PYTHON), "-u", "drone_racer/rl/rsl_rl/train.py",
        "--task", TASK, "--headless", "--num_envs", str(args.num_envs),
        "--max_iterations", str(args.iterations), "--checkpoint", str(expanded),
        "--logger", args.logger, "--log_project_name", os.environ.get("WANDB_PROJECT", "q2-fast8"),
        "--run_name", args.run_name,
        # Keep the proven 100 Hz policy cadence. Deployment now also runs near 100 Hz.
        "env.decimation=4", "env.sim.render_interval=4", "env.episode_length_s=30.0",
        "env.commands.target.pad_start_frac=0.7",
        # Measured AIGP uncertainty: sample-and-hold, lag, rate authority and thrust/plant spread.
        "env.actions.control_action.dr_action_latency_jitter=[0,8]",
        "env.actions.control_action.dr_tau_up=[0.04,0.35]",
        "env.actions.control_action.dr_tau_down=[0.04,0.35]",
        "env.actions.control_action.dr_rate_gain_scale=[[0.45,1.35],[0.45,1.35],[0.4,1.35]]",
        "env.actions.control_action.dr_t2w_scale=[0.6,1.35]",
        "env.actions.control_action.dr_drag_coef_scale=[0.6,1.4]",
        "env.actions.control_action.dr_inertia_scale=[0.65,1.4]",
        "env.events.randomize_mass.params.mass_distribution_params=[0.85,1.15]",
        "env.events.randomize_com.params.com_range.x=[-0.025,0.025]",
        "env.events.randomize_com.params.com_range.y=[-0.025,0.025]",
        "env.events.randomize_com.params.com_range.z=[-0.025,0.025]",
        # Stage 1 isolates control stability. Measured perception corruption is stage 2.
        "env.observations.policy.enable_corruption=false",
    ]
    print("Launching:", " ".join(command), flush=True)
    return subprocess.run(command, cwd=REPO, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
