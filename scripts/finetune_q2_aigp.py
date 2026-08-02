#!/usr/bin/env python3
"""Fine-tune the best Q2 policy for the measured AIGP control interface.

The deployed perception/control path delivers a new policy command at roughly
20 Hz, while the original policy learned at 100 Hz.  This script deliberately
changes that cadence, starts most episodes seated on the Q2 pad, and samples
the latency and plant response that remain uncertain.  It writes a new run;
the source checkpoint is never modified.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess


REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO / "vendor/env_isaaclab5/bin/python"
TASK = "Isaac-Drone-Racer-Q2-Fast8-v14"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=REPO / "checkpoints/q2_fast8_best.pt")
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--run-name", default="q2_aigp_20hz_pad_finetune")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint = args.checkpoint.resolve()
    assert checkpoint.is_file(), checkpoint
    assert PYTHON.is_file(), PYTHON

    seed = REPO / "checkpoints/q2_aigp_20hz_rewarmed.pt"
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "OMNI_KIT_ACCEPT_EULA": "YES",
        "PYTHONPATH": f".:{REPO / 'scripts'}",
    }
    subprocess.run(
        [
            str(PYTHON),
            "scripts/rewarm_checkpoint.py",
            str(checkpoint),
            str(seed),
            "--std",
            "0.08",
            "0.08",
            "0.05",
            "0.07",
            "--normalizer-count",
            "100000",
        ],
        cwd=REPO,
        env=env,
        check=True,
    )

    command = [
        str(PYTHON),
        "-u",
        "drone_racer/rl/rsl_rl/train.py",
        "--task",
        TASK,
        "--headless",
        "--num_envs",
        str(args.num_envs),
        "--max_iterations",
        str(args.iterations),
        "--checkpoint",
        str(seed),
        "--logger",
        "wandb",
        "--log_project_name",
        os.environ.get("WANDB_PROJECT", "q2-fast8"),
        "--run_name",
        args.run_name,
        # 2.5 ms physics x 20 = 50 ms policy period: the measured live cadence.
        "env.decimation=20",
        "env.sim.render_interval=20",
        "env.episode_length_s=30.0",
        # Make the scored initial condition common without erasing mid-course practice.
        "env.commands.target.pad_start_frac=0.7",
        # At 20 Hz, 0--2 delayed actions covers the observed 0--100 ms interface delay.
        "env.actions.control_action.dr_action_latency_jitter=[0,2]",
        "env.actions.control_action.dr_tau_up=[0.08,0.35]",
        "env.actions.control_action.dr_tau_down=[0.08,0.35]",
        "env.actions.control_action.dr_rate_gain_scale=[[0.65,1.25],[0.65,1.25],[0.6,1.25]]",
        "env.actions.control_action.dr_t2w_scale=[0.75,1.2]",
        "env.actions.control_action.dr_drag_coef_scale=[0.7,1.3]",
        "env.actions.control_action.dr_inertia_scale=[0.75,1.3]",
        # The 30-run diagnosis showed instability even without FPV; isolate dynamics first.
        "env.observations.policy.enable_corruption=false",
    ]
    print("Launching:", " ".join(command), flush=True)
    return subprocess.run(command, cwd=REPO, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
