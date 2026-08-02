#!/usr/bin/env python3
"""Five-way PPO campaign for the measured AIGP plant and live cadence."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO / "vendor/env_isaaclab5/bin/python"
TRAIN_TASK = "Isaac-Drone-Racer-Q2-AIGP-Robust-v1"
PLAY_TASK = "Isaac-Drone-Racer-Q2-AIGP-Robust-Play-v1"
EXPERIMENT = REPO / "logs/rsl_rl/drone_racer_q2_aigp_robust"
RUNLOGS = REPO / "logs/runlogs"
OUTPUT = REPO / "outputs/measured_plant_campaign"
STATE = OUTPUT / "summary.json"
DEFAULT_SEED = REPO / "checkpoints/q2_aigp_transfer_best.pt"
RATE_POLES = (122.0, 119.6, 42.9)
RATE_ACCEL_CAPS = (180.0, 125.0, 95.0)
THRUST_TO_WEIGHT_MAX = 5.0
EVALUATION_SEEDS = (31, 32, 33, 34)


@dataclass(frozen=True)
class Variation:
    name: str
    latency_jitter_steps: int
    sensor_corruption: bool
    robust_plant: bool


VARIATIONS = (
    Variation("identified_clean", 0, False, False),
    Variation("identified_delay_jitter", 1, False, False),
    Variation("fusion_clean_plant", 1, True, False),
    Variation("fusion_robust_plant", 1, True, True),
    Variation("fusion_wide_delay", 2, True, True),
)


def newest_checkpoint(run: Path) -> Path:
    checkpoints = [
        path
        for path in run.glob("model_*.pt")
        if re.fullmatch(r"model_\d+\.pt", path.name)
    ]
    assert checkpoints, run
    return max(checkpoints, key=lambda path: int(path.stem.split("_")[1]))


def plant_overrides(variation: Variation) -> list[str]:
    overrides = [
        "env.decimation=4",
        "env.sim.render_interval=4",
        "env.episode_length_s=30.0",
        "env.commands.target.pad_start_frac=0.7",
        f"env.actions.control_action.rate_poles={list(RATE_POLES)}",
        f"env.actions.control_action.rate_acc_caps={list(RATE_ACCEL_CAPS)}",
        f"env.actions.control_action.thrust_to_weight_max={THRUST_TO_WEIGHT_MAX}",
        "env.actions.control_action.action_latency_steps=[3,3,2,3]",
        f"env.actions.control_action.dr_action_latency_jitter=[-{variation.latency_jitter_steps},{variation.latency_jitter_steps}]",
        "env.events.randomize_mass.params.mass_distribution_params=[1.0,1.0]",
        "env.events.randomize_com.params.com_range.x=[0.0,0.0]",
        "env.events.randomize_com.params.com_range.y=[0.0,0.0]",
        "env.events.randomize_com.params.com_range.z=[0.0,0.0]",
        "env.events.randomize_body.params.scale_range=[1.45,1.45]",
        "env.events.wind_push.params.force_range=[0.0,0.0]",
        "env.events.wind_push.params.torque_range=[0.0,0.0]",
    ]
    if variation.robust_plant:
        overrides.extend(
            [
                # Per-run pole IQR divided by the measured medians.
                "env.actions.control_action.dr_rate_gain_scale=[[0.907,1.072],[0.951,1.086],[0.920,1.029]]",
                "env.actions.control_action.dr_t2w_scale=[0.9,1.1]",
                "env.actions.control_action.dr_drag_coef_scale=[0.9,1.1]",
                "env.actions.control_action.dr_inertia_scale=[0.9,1.1]",
                "env.actions.control_action.dr_tau_up=[0.12,0.23]",
                "env.actions.control_action.dr_tau_down=[0.12,0.23]",
            ]
        )
    else:
        overrides.extend(
            [
                "env.actions.control_action.dr_rate_gain_scale=[[1.0,1.0],[1.0,1.0],[1.0,1.0]]",
                "env.actions.control_action.dr_t2w_scale=[1.0,1.0]",
                "env.actions.control_action.dr_drag_coef_scale=[1.0,1.0]",
                "env.actions.control_action.dr_inertia_scale=[1.0,1.0]",
                "env.actions.control_action.dr_tau_up=[0.18,0.18]",
                "env.actions.control_action.dr_tau_down=[0.18,0.18]",
            ]
        )
    return overrides


def sensor_overrides(enabled: bool) -> list[str]:
    if not enabled:
        return ["env.observations.policy.enable_corruption=false"]
    return [
        "env.observations.policy.enable_corruption=true",
        "env.observations.policy.gate_uv.params.corner_jitter_px=2.0",
        "env.observations.policy.gate_uv.params.corner_dropout=0.04",
        "env.observations.policy.gate_uv.params.detection_dropout=0.1315",
        "env.observations.policy.gate_uv.params.corner_swap=0.03",
        "env.observations.policy.next_gate_uv.params.corner_jitter_px=0.0",
        "env.observations.policy.next_gate_uv.params.corner_dropout=0.0",
        "env.observations.policy.next_gate_uv.params.detection_dropout=0.0",
        "env.observations.policy.next_gate_uv.params.corner_swap=0.0",
        "env.observations.policy.next_gate_uv.params.bearing_mrad=[0.0,0.0]",
        "env.observations.policy.next_gate_uv.params.range_frac=[0.0,0.0]",
        "env.observations.policy.next_gate_uv.params.ego_noise_m=1.5",
        "env.observations.policy.next_gate_uv.params.ego_noise_tau_s=1.0",
    ]


def training_command(
    variation: Variation,
    checkpoint: Path,
    num_envs: int,
    iterations: int,
    seed: int,
    logger: str,
) -> list[str]:
    return [
        str(PYTHON),
        "-u",
        "drone_racer/rl/rsl_rl/train.py",
        "--task",
        TRAIN_TASK,
        "--headless",
        "--num_envs",
        str(num_envs),
        "--seed",
        str(seed),
        "--max_iterations",
        str(iterations),
        "--checkpoint",
        str(checkpoint),
        "--weights-only",
        "--logger",
        logger,
        "--log_project_name",
        os.environ.get("WANDB_PROJECT", "q2-fast8"),
        "--run_name",
        f"measured_plant_{variation.name}",
        *plant_overrides(variation),
        *sensor_overrides(variation.sensor_corruption),
    ]


def evaluation_overrides() -> list[str]:
    target = Variation("identified_eval", 0, False, False)
    return [
        *(
            override
            for override in plant_overrides(target)
            if not override.startswith("env.events.")
        ),
        # Play mode has no dynamics-reset event; keep evaluation deterministic.
        "env.actions.control_action.dr_action_latency_jitter=[0,0]",
    ]


def train_variation(
    variation: Variation,
    checkpoint: Path,
    num_envs: int,
    iterations: int,
    seed: int,
    logger: str,
    dry_run: bool,
) -> Path:
    command = training_command(
        variation, checkpoint, num_envs, iterations, seed, logger
    )
    if dry_run:
        print(" ".join(command))
        return checkpoint
    before = set(EXPERIMENT.iterdir()) if EXPERIMENT.is_dir() else set()
    logfile = RUNLOGS / f"measured_plant_{variation.name}.log"
    with logfile.open("w") as stream:
        result = subprocess.run(
            command,
            cwd=REPO,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    assert result.returncode == 0, logfile
    created = sorted(set(EXPERIMENT.iterdir()) - before)
    assert created, EXPERIMENT
    return newest_checkpoint(created[-1])


def evaluate(
    variation: Variation,
    checkpoint: Path,
    seed: int,
    attempts: int,
    noise: bool,
    dry_run: bool,
) -> dict[str, Any]:
    mode = "noise" if noise else "clean"
    output = OUTPUT / f"{variation.name}_{mode}_seed{seed}.json"
    command = [
        str(PYTHON),
        "scripts/eval_pad_start.py",
        "--task",
        PLAY_TASK,
        "--checkpoint",
        str(checkpoint),
        "--num_envs",
        str(attempts),
        "--seed",
        str(seed),
        "--target-lap-s",
        "11.0",
        "--json_out",
        str(output),
    ]
    if noise:
        command.append("--noise")
    command.extend(evaluation_overrides())
    if dry_run:
        print(" ".join(command))
        return {"dry_run": True}
    result = subprocess.run(command, cwd=REPO, check=False)
    assert result.returncode == 0, output
    return json.loads(output.read_text())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_SEED)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--attempts", type=int, default=256)
    parser.add_argument("--training-seed", type=int, default=20260802)
    parser.add_argument("--logger", choices=("tensorboard", "wandb"), default="wandb")
    parser.add_argument(
        "--variations",
        nargs="+",
        choices=tuple(variation.name for variation in VARIATIONS),
        default=[variation.name for variation in VARIATIONS],
    )
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    assert checkpoint.is_file() and PYTHON.is_file()
    assert args.num_envs > 0 and args.iterations >= 0 and args.attempts > 0
    RUNLOGS.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    selected = [
        variation for variation in VARIATIONS if variation.name in args.variations
    ]
    assert len(selected) == len(args.variations)
    records: list[dict[str, Any]] = []
    if args.skip_baseline and STATE.is_file():
        previous = json.loads(STATE.read_text())
        records = list(previous["variations"])
    if not args.skip_baseline and not args.skip_evaluation:
        baseline = Variation("incumbent", 10, 0, False, False)
        records.append(
            {
                "variation": baseline.name,
                "checkpoint": str(checkpoint),
                "clean": [
                    evaluate(
                        baseline, checkpoint, seed, args.attempts, False, args.dry_run
                    )
                    for seed in EVALUATION_SEEDS
                ],
                "noisy": [
                    evaluate(
                        baseline, checkpoint, seed, args.attempts, True, args.dry_run
                    )
                    for seed in EVALUATION_SEEDS
                ],
            }
        )
        if not args.dry_run:
            STATE.write_text(json.dumps({"variations": records}, indent=2) + "\n")
    if args.baseline_only:
        return 0
    for index, variation in enumerate(selected):
        print(f"[{time.strftime('%H:%M:%S')}] training {variation.name}", flush=True)
        trained = train_variation(
            variation,
            checkpoint,
            args.num_envs,
            args.iterations,
            args.training_seed + index,
            args.logger,
            args.dry_run,
        )
        clean = (
            []
            if args.skip_evaluation
            else [
                evaluate(variation, trained, seed, args.attempts, False, args.dry_run)
                for seed in EVALUATION_SEEDS
            ]
        )
        noisy = (
            []
            if args.skip_evaluation
            else [
                evaluate(variation, trained, seed, args.attempts, True, args.dry_run)
                for seed in EVALUATION_SEEDS
            ]
        )
        records.append(
            {
                "variation": variation.name,
                "checkpoint": str(trained),
                "clean": clean,
                "noisy": noisy,
            }
        )
        if not args.dry_run:
            STATE.write_text(json.dumps({"variations": records}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
