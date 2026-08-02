#!/usr/bin/env python3
"""Offline-calibrated PPO campaign for fast, robust Isaac-to-AIGP transfer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any


REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO / "vendor/env_isaaclab5/bin/python"
TRAIN_TASK = "Isaac-Drone-Racer-Q2-AIGP-Robust-v1"
PLAY_TASK = "Isaac-Drone-Racer-Q2-AIGP-Robust-Play-v1"
EXPERIMENT = REPO / "logs/rsl_rl/drone_racer_q2_aigp_robust"
RUNLOGS = REPO / "logs/runlogs"
STATE = REPO / "outputs/aigp_transfer_campaign.json"
PROFILE = REPO / "outputs/aigp_offline_profile.json"
INCUMBENT = REPO / "checkpoints/q2_aigp_transfer_best.pt"
EXPANDED_SEED = REPO / "checkpoints/q2_aigp_transfer_4x512_seed.pt"
MAPPING = REPO.parent / "q2-bc-live/q2ppo/outputs/aigp_rate_mapping_4x.json"
TARGET_LAP_S = 11.0
MIN_SPEED_STAGE_GAIN_S = 0.5


@dataclass(frozen=True)
class Stage:
    name: str
    iterations: int
    progress_weight: float
    corruption: bool
    overrides: tuple[str, ...]


STAGES = (
    Stage(
        "contract",
        250,
        40.0,
        False,
        (
            "env.actions.control_action.dr_action_latency_jitter=[0,1]",
            "env.actions.control_action.dr_tau_up=[0.12,0.23]",
            "env.actions.control_action.dr_tau_down=[0.12,0.23]",
            "env.actions.control_action.dr_rate_gain_scale=[[0.9,1.1],[0.9,1.1],[0.85,1.1]]",
            "env.actions.control_action.dr_t2w_scale=[0.9,1.1]",
            "env.actions.control_action.dr_drag_coef_scale=[0.9,1.1]",
            "env.actions.control_action.dr_inertia_scale=[0.9,1.1]",
            "env.events.randomize_mass.params.mass_distribution_params=[1.0,1.0]",
            "env.events.randomize_com.params.com_range.x=[0.0,0.0]",
            "env.events.randomize_com.params.com_range.y=[0.0,0.0]",
            "env.events.randomize_com.params.com_range.z=[0.0,0.0]",
            "env.events.randomize_body.params.scale_range=[1.45,1.45]",
            "env.events.wind_push.params.force_range=[0.0,0.0]",
            "env.events.wind_push.params.torque_range=[0.0,0.0]",
        ),
    ),
    Stage(
        "plant",
        350,
        44.0,
        False,
        (
            "env.actions.control_action.dr_action_latency_jitter=[0,3]",
            "env.actions.control_action.dr_tau_up=[0.05,0.35]",
            "env.actions.control_action.dr_tau_down=[0.05,0.35]",
            "env.actions.control_action.dr_rate_gain_scale=[[0.5,1.35],[0.5,1.35],[0.45,1.35]]",
            "env.actions.control_action.dr_t2w_scale=[0.68,1.32]",
            "env.actions.control_action.dr_drag_coef_scale=[0.65,1.35]",
            "env.actions.control_action.dr_inertia_scale=[0.7,1.35]",
            "env.events.randomize_mass.params.mass_distribution_params=[0.85,1.15]",
            "env.events.randomize_com.params.com_range.x=[-0.025,0.025]",
            "env.events.randomize_com.params.com_range.y=[-0.025,0.025]",
            "env.events.randomize_com.params.com_range.z=[-0.025,0.025]",
        ),
    ),
    Stage(
        "sensors",
        350,
        46.0,
        True,
        (
            "env.actions.control_action.dr_action_latency_jitter=[0,3]",
            "env.actions.control_action.dr_tau_up=[0.05,0.35]",
            "env.actions.control_action.dr_tau_down=[0.05,0.35]",
            "env.actions.control_action.dr_rate_gain_scale=[[0.5,1.35],[0.5,1.35],[0.45,1.35]]",
            "env.actions.control_action.dr_t2w_scale=[0.68,1.32]",
            "env.actions.control_action.dr_drag_coef_scale=[0.65,1.35]",
            "env.actions.control_action.dr_inertia_scale=[0.7,1.35]",
        ),
    ),
    Stage(
        "speed",
        450,
        56.0,
        True,
        (
            "env.actions.control_action.dr_action_latency_jitter=[0,3]",
            "env.actions.control_action.dr_tau_up=[0.05,0.35]",
            "env.actions.control_action.dr_tau_down=[0.05,0.35]",
            "env.actions.control_action.dr_rate_gain_scale=[[0.5,1.35],[0.5,1.35],[0.45,1.35]]",
            "env.actions.control_action.dr_t2w_scale=[0.68,1.32]",
            "env.actions.control_action.dr_drag_coef_scale=[0.65,1.35]",
            "env.actions.control_action.dr_inertia_scale=[0.7,1.35]",
        ),
    ),
)


def log(message: str) -> None:
    print(f"[aigp-transfer {time.strftime('%H:%M:%S')}] {message}", flush=True)


def newest_checkpoint(run: Path) -> Path:
    checkpoints = [path for path in run.glob("model_*.pt") if re.fullmatch(r"model_\d+\.pt", path.name)]
    assert checkpoints, run
    return max(checkpoints, key=lambda path: int(path.stem.split("_")[1]))


def profile_offline_data() -> dict[str, Any]:
    subprocess.run(
        [str(PYTHON), "scripts/profile_aigp_offline_data.py", "--out", str(PROFILE)],
        cwd=REPO,
        check=True,
    )
    profile = json.loads(PROFILE.read_text())
    assert profile["sources"]["jsonl_records"] > 0
    assert profile["sources"]["rollout_files"] > 0
    assert profile["sources"]["control_tapes"] > 0
    return profile


def prepare_seed(source: Path) -> None:
    subprocess.run(
        [str(PYTHON), "scripts/expand_fast8_checkpoint.py", str(source), str(EXPANDED_SEED)],
        cwd=REPO,
        check=True,
    )
    shutil.copy2(EXPANDED_SEED, INCUMBENT)


def perception_overrides(profile: dict[str, Any], enabled: bool) -> list[str]:
    contract = profile["campaign_contract"]
    if not enabled:
        return ["env.observations.policy.enable_corruption=false"]
    dropout = float(contract["detector_dropout"])
    jitter = float(contract["corner_jitter_px"])
    return [
        "env.observations.policy.enable_corruption=true",
        # Current gate: a live detector, with independent regression failures.
        f"env.observations.policy.gate_uv.params.corner_jitter_px={jitter}",
        "env.observations.policy.gate_uv.params.corner_dropout=0.04",
        f"env.observations.policy.gate_uv.params.detection_dropout={dropout:.4f}",
        "env.observations.policy.gate_uv.params.corner_swap=0.03",
        "env.observations.policy.gate_uv.params.ego_noise_m=0.0",
        # Next gate: deterministic map geometry projected through the estimated
        # pose. It cannot suffer detector dropout, corner swaps, or independent
        # corner regression noise. Its uncertainty is coherent VIO/pose error.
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
    stage: Stage,
    seed: Path,
    envs: int,
    training_seed: int,
    profile: dict[str, Any],
    iterations: int,
    logger: str,
    run_name: str,
) -> list[str]:
    return [
        str(PYTHON), "-u", "drone_racer/rl/rsl_rl/train.py",
        "--task", TRAIN_TASK, "--headless", "--num_envs", str(envs),
        "--seed", str(training_seed),
        "--max_iterations", str(iterations), "--checkpoint", str(seed),
        "--weights-only",
        "--logger", logger, "--log_project_name", os.environ.get("WANDB_PROJECT", "q2-fast8"),
        "--run_name", run_name,
        "env.decimation=4", "env.sim.render_interval=4", "env.episode_length_s=30.0",
        "env.commands.target.pad_start_frac=0.7",
        f"env.rewards.progress.weight={stage.progress_weight}",
        # Keep the proven living and terminal rewards. Failed speed runs changed these.
        "env.rewards.living.weight=-0.5", "env.rewards.fast_finish.weight=0.0",
        *stage.overrides,
        *perception_overrides(profile, stage.corruption),
    ]


def capacity_probe(
    seed: Path, envs: int, training_seed: int, profile: dict[str, Any]
) -> None:
    logfile = RUNLOGS / "aigp_transfer_capacity_probe.log"
    command = training_command(
        STAGES[0],
        seed,
        envs,
        training_seed,
        profile,
        0,
        "tensorboard",
        "capacity_probe_4x512",
    )
    log(f"capacity probe: constructing {envs} environments with zero PPO updates")
    with logfile.open("w") as stream:
        result = subprocess.run(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
    assert result.returncode == 0, logfile


def train(
    stage: Stage,
    seed: Path,
    envs: int,
    training_seed: int,
    profile: dict[str, Any],
) -> Path:
    before = set(EXPERIMENT.iterdir()) if EXPERIMENT.is_dir() else set()
    run_name = f"offline_{stage.name}_4x512"
    logfile = RUNLOGS / f"aigp_transfer_{stage.name}.log"
    command = training_command(
        stage,
        seed,
        envs,
        training_seed,
        profile,
        stage.iterations,
        "wandb",
        run_name,
    )
    log(f"training {stage.name}: {stage.iterations} iterations -> {logfile.name}")
    with logfile.open("w") as stream:
        result = subprocess.run(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
    assert result.returncode == 0, logfile
    after = set(EXPERIMENT.iterdir())
    created = sorted(after - before)
    assert created, EXPERIMENT
    return newest_checkpoint(created[-1])


def evaluate(
    checkpoint: Path,
    attempts: int,
    evaluation_seed: int,
    noise: bool,
    tag: str,
    profile: dict[str, Any],
) -> dict[str, Any]:
    suffix = f"{'noise' if noise else 'clean'}_seed{evaluation_seed}"
    out = REPO / f"outputs/aigp_transfer_eval_{tag}_{suffix}.json"
    trajectory = REPO / f"outputs/aigp_transfer_lap_{tag}_{suffix}.npz"
    command = [
        str(PYTHON), "scripts/eval_pad_start.py", "--task", PLAY_TASK,
        "--checkpoint", str(checkpoint), "--num_envs", str(attempts),
        "--seed", str(evaluation_seed),
        "--target-lap-s", str(TARGET_LAP_S),
        "--json_out", str(out), "--trajectory_out", str(trajectory),
        "env.episode_length_s=30.0",
    ]
    if noise:
        command.insert(-1, "--noise")
        command.extend(perception_overrides(profile, True)[1:])
    result = subprocess.run(command, cwd=REPO)
    assert result.returncode == 0
    return json.loads(out.read_text())


def acceptable(clean: list[dict[str, Any]], noisy: list[dict[str, Any]]) -> bool:
    return all(
        clean_result["frac_complete"] >= 0.80
        and noisy_result["frac_complete"] >= 0.40
        and clean_result["mean_gates"] >= 15.0
        and noisy_result["mean_gates"] >= 10.0
        for clean_result, noisy_result in zip(clean, noisy, strict=True)
    )


def score(
    clean: list[dict[str, Any]], noisy: list[dict[str, Any]]
) -> tuple[float, float, float]:
    clean_completion = sum(result["frac_complete"] for result in clean) / len(clean)
    noisy_completion = sum(result["frac_complete"] for result in noisy) / len(noisy)
    laps = [
        float(result["best_lap_s"])
        for result in clean
        if result["best_lap_s"] is not None
    ]
    mean_lap = sum(laps) / len(laps) if laps else 1000.0
    return noisy_completion, clean_completion, -mean_lap


def completion_mean(results: list[dict[str, Any]]) -> float:
    return sum(result["frac_complete"] for result in results) / len(results)


def best_lap_mean(results: list[dict[str, Any]]) -> float:
    laps = [
        float(result["best_lap_s"])
        for result in results
        if result["best_lap_s"] is not None
    ]
    return sum(laps) / len(laps) if laps else 1000.0


def replicated_transfer_improved(
    clean: list[dict[str, Any]],
    noisy: list[dict[str, Any]],
    incumbent_clean: list[dict[str, Any]],
    incumbent_noisy: list[dict[str, Any]],
) -> bool:
    """Require a useful replicated gain without hiding a bad evaluation seed."""
    assert len(clean) == len(noisy) == len(incumbent_clean) == len(incumbent_noisy)
    clean_regressions = [
        candidate["frac_complete"] - incumbent["frac_complete"]
        for candidate, incumbent in zip(clean, incumbent_clean, strict=True)
    ]
    noisy_regressions = [
        candidate["frac_complete"] - incumbent["frac_complete"]
        for candidate, incumbent in zip(noisy, incumbent_noisy, strict=True)
    ]
    noisy_gain = completion_mean(noisy) - completion_mean(incumbent_noisy)
    clean_gain = completion_mean(clean) - completion_mean(incumbent_clean)
    return (
        acceptable(clean, noisy)
        # With 256 attempts per seed, changes smaller than roughly two points
        # are not a useful basis for automatic promotion.
        and noisy_gain >= 0.02
        and clean_gain >= -0.02
        # A mean must not conceal a candidate that fails on one randomization.
        and min(clean_regressions) >= -0.04
        and min(noisy_regressions) >= -0.04
    )


def speed_improved(
    clean: list[dict[str, Any]],
    noisy: list[dict[str, Any]],
    incumbent_clean: list[dict[str, Any]],
    incumbent_noisy: list[dict[str, Any]],
) -> bool:
    """Require measurable speed without repeating the failed reward hacks."""
    return (
        acceptable(clean, noisy)
        and completion_mean(clean) >= completion_mean(incumbent_clean) - 0.02
        and completion_mean(noisy) >= completion_mean(incumbent_noisy) - 0.03
        and best_lap_mean(clean)
        <= best_lap_mean(incumbent_clean) - MIN_SPEED_STAGE_GAIN_S
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, default=REPO / "checkpoints/q2_fast8_best.pt")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--attempts", type=int, default=128)
    parser.add_argument("--training-seed", type=int, default=1)
    parser.add_argument("--evaluation-seeds", type=int, nargs="+", default=(1, 2))
    args = parser.parse_args()
    assert args.seed.is_file()
    RUNLOGS.mkdir(parents=True, exist_ok=True)

    profile = profile_offline_data()
    prepare_seed(args.seed)
    subprocess.run(
        [
            str(PYTHON),
            "scripts/preflight_aigp_transfer.py",
            "--source", str(args.seed),
            "--expanded", str(EXPANDED_SEED),
            "--mapping", str(MAPPING),
            "--profile", str(PROFILE),
            "--training-envs", str(args.num_envs),
            "--evaluation-attempts", str(args.attempts),
            "--evaluation-seeds", *[str(seed) for seed in args.evaluation_seeds],
        ],
        cwd=REPO,
        check=True,
    )
    capacity_probe(INCUMBENT, args.num_envs, args.training_seed, profile)
    assert len(args.evaluation_seeds) >= 2
    baseline_clean = [
        evaluate(INCUMBENT, args.attempts, seed, False, "baseline", profile)
        for seed in args.evaluation_seeds
    ]
    baseline_noisy = [
        evaluate(INCUMBENT, args.attempts, seed, True, "baseline", profile)
        for seed in args.evaluation_seeds
    ]
    state: dict[str, Any] = {
        "profile": str(PROFILE), "stages": [], "incumbent": str(INCUMBENT),
        "baseline": {"clean": baseline_clean, "noisy": baseline_noisy},
    }
    STATE.write_text(json.dumps(state, indent=2) + "\n")
    best_score = score(baseline_clean, baseline_noisy)
    incumbent_clean = baseline_clean
    incumbent_noisy = baseline_noisy
    log(
        f"baseline: clean {100 * completion_mean(baseline_clean):.1f}% / "
        f"noisy {100 * completion_mean(baseline_noisy):.1f}% / "
        f"score {best_score}"
    )
    seed = INCUMBENT
    for stage in STAGES:
        checkpoint = train(stage, seed, args.num_envs, args.training_seed, profile)
        clean = [
            evaluate(checkpoint, args.attempts, evaluation_seed, False, stage.name, profile)
            for evaluation_seed in args.evaluation_seeds
        ]
        noisy = [
            evaluate(checkpoint, args.attempts, evaluation_seed, True, stage.name, profile)
            for evaluation_seed in args.evaluation_seeds
        ]
        stage_score = score(clean, noisy)
        promoted = (
            speed_improved(clean, noisy, incumbent_clean, incumbent_noisy)
            if stage.name == "speed"
            else replicated_transfer_improved(
                clean, noisy, incumbent_clean, incumbent_noisy
            )
        )
        if promoted:
            shutil.copy2(checkpoint, INCUMBENT)
            seed = INCUMBENT
            best_score = stage_score
            incumbent_clean = clean
            incumbent_noisy = noisy
        state["stages"].append(
            {"name": stage.name, "checkpoint": str(checkpoint), "clean": clean,
             "noisy": noisy, "promoted": promoted}
        )
        STATE.write_text(json.dumps(state, indent=2) + "\n")
        log(
            f"{stage.name}: clean {100 * completion_mean(clean):.1f}% / "
            f"noisy {100 * completion_mean(noisy):.1f}% / score {stage_score} / "
            f"{'PROMOTED' if promoted else 'rejected'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
