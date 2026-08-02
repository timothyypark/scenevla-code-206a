#!/usr/bin/env python3
"""Conservatively fine-tune the verified PPO on exact AIGP crossing states."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO / "vendor/env_isaaclab5/bin/python"
TASK = "Isaac-Drone-Racer-Q2-AIGP-Rail-v1"
DEFAULT_RAIL = REPO / "drone_racer/tracks/q2_aigp_tape_rail.json"


def training_command(args: argparse.Namespace) -> list[str]:
    checkpoint = args.checkpoint.resolve()
    rail = args.rail.resolve()
    assert checkpoint.is_file() and rail.is_file()
    return [
        "uv",
        "run",
        "--python",
        str(PYTHON),
        "--no-project",
        "python",
        "-u",
        "drone_racer/rl/rsl_rl/train.py",
        "--task",
        TASK,
        "--headless",
        "--num_envs",
        str(args.num_envs),
        "--seed",
        str(args.seed),
        "--max_iterations",
        str(args.iterations),
        "--checkpoint",
        str(checkpoint),
        "--weights-only",
        "--logger",
        args.logger,
        "--run_name",
        args.run_name,
        "env.decimation=4",
        "env.sim.render_interval=4",
        "env.episode_length_s=20.0",
        f"env.commands.target.rail_json={rail}",
        f"env.commands.target.rail_start_pad_frac={args.rail_start_pad_frac}",
        f"env.observations.policy.next_gate_uv.params.coordinate_limit={args.next_gate_coordinate_limit}",
        f"env.observations.policy.next_gate_uv.params.angular_fallback_blend={args.next_gate_angular_blend}",
        "env.actions.control_action.dr_action_latency_jitter=[0,2]",
        "env.actions.control_action.dr_tau_up=[0.12,0.23]",
        "env.actions.control_action.dr_tau_down=[0.12,0.23]",
        "env.actions.control_action.dr_rate_gain_scale=[[0.9,1.1],[0.9,1.1],[0.85,1.1]]",
        "env.actions.control_action.dr_t2w_scale=[0.9,1.1]",
        "env.actions.control_action.dr_drag_coef_scale=[0.85,1.15]",
        "env.actions.control_action.dr_inertia_scale=[0.9,1.1]",
        "env.events.randomize_mass.params.mass_distribution_params=[1.0,1.0]",
        "env.events.randomize_com.params.com_range.x=[0.0,0.0]",
        "env.events.randomize_com.params.com_range.y=[0.0,0.0]",
        "env.events.randomize_com.params.com_range.z=[0.0,0.0]",
        "env.events.randomize_body.params.scale_range=[1.45,1.45]",
        "env.events.wind_push.params.force_range=[0.0,0.0]",
        "env.events.wind_push.params.torque_range=[0.0,0.0]",
        "env.observations.policy.enable_corruption=false",
        # Preserve the proven reward contract. This stage changes state
        # coverage, not incentives, plant identity, and sensors all at once.
        "env.rewards.progress.weight=40.0",
        "env.rewards.living.weight=-0.5",
        "env.rewards.fast_finish.weight=0.0",
        f"env.rewards.crash.weight={args.crash_weight}",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=REPO / "checkpoints/q2_aigp_transfer_best.pt"
    )
    parser.add_argument("--rail", type=Path, default=DEFAULT_RAIL)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--rail-start-pad-frac", type=float, default=0.25)
    parser.add_argument("--crash-weight", type=float, default=-50.0)
    parser.add_argument("--next-gate-coordinate-limit", type=float, default=1.0)
    parser.add_argument("--next-gate-angular-blend", type=float, default=0.0)
    parser.add_argument("--run-name", default="aigp_exact_rail_stage1")
    parser.add_argument(
        "--logger", choices=("tensorboard", "wandb"), default="tensorboard"
    )
    args = parser.parse_args()
    assert args.num_envs > 0 and 0 < args.iterations <= 1000
    assert (
        0.0 <= args.rail_start_pad_frac <= 1.0
        and args.crash_weight < 0.0
        and args.next_gate_coordinate_limit >= 1.0
        and 0.0 <= args.next_gate_angular_blend <= 1.0
    )
    assert args.run_name and "/" not in args.run_name
    command = training_command(args)
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "0",
        "OMNI_KIT_ACCEPT_EULA": "YES",
    }
    print("Launching:", " ".join(command), flush=True)
    return subprocess.run(command, cwd=REPO, env=environment, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
