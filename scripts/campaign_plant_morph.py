#!/usr/bin/env python3
"""Gate a function-preserving PPO teacher through the AIGP plant contract."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO / "vendor/env_isaaclab5/bin/python"
UV = ("uv", "run", "--no-project", str(PYTHON))
TRAIN_TASK = "Isaac-Drone-Racer-Q2-Plant-Morph-v1"
PLAY_TASK = "Isaac-Drone-Racer-Q2-Plant-Morph-Play-v1"
EXPERIMENT = REPO / "logs/rsl_rl/drone_racer_q2_plant_morph"
OUTPUT = REPO / "outputs/plant_morph"


@dataclass(frozen=True)
class Plant:
    max_rates: tuple[float, float, float]
    accel_caps: tuple[float, float, float]
    rate_poles: tuple[float, float, float]
    thrust_curve: tuple[float, float, float]
    thrust_cap: float
    latency: tuple[int, int, int, int]
    squash_blend: float


@dataclass(frozen=True)
class Stage:
    alpha: float
    iterations: int
    minimum_completion: float


# Rate poles and transport delay MUST move together, because they describe the
# same physical lag and the morph would otherwise stack both.
#
# The deployment poles below were identified from the ten recorded manual
# flights in the deployment repo (benchmark/data/q2_run_*), by integrating a
# candidate plant forward over 200 ms windows against the measured command
# stream and scoring rollout error -- not by regressing a differentiated rate,
# which reads low because differentiating a noisy signal attenuates the
# coefficient. Searching (pole, delay) jointly puts the optimum at
# 45/42/48 1/s with ZERO delay, and the delay-free model beats the previous
# 122/119.6/42.9 + 34 ms pairing by 2.1x/2.4x/1.3x RMS on roll/pitch/yaw.
# Forcing the 34 ms delay back in drives the best-fitting pole to ~180 and is
# still 2x worse, so the two parameters are confounded but the data clearly
# prefers this end of the trade-off.
#
# CAVEAT worth resolving before trusting this over the incumbent: manual flight
# is passive, poorly excited data (per-run R^2 0.62-0.75), and the incumbent
# poles come from a DESIGNED EXCITATION campaign (see the note above
# ``_max_latency`` in drone_racer/mdp/ctbr_actions.py), which is the better
# instrument for separating a transport delay from a fast inner loop. If that
# excitation data still exists, re-run the rollout comparison on it; if it
# disagrees with this, believe it and revert this block.
INCUMBENT = Plant(
    max_rates=(3.0, 3.0, 3.0),
    accel_caps=(165.3, 114.6, 87.4),
    rate_poles=(122.0, 119.6, 42.9),
    thrust_curve=(7.435, 1.537, -0.024),
    thrust_cap=4.5,
    latency=(0, 0, 0, 0),
    squash_blend=0.0,
)
DEPLOYMENT = Plant(
    max_rates=(1.65, 1.65, 1.30),
    accel_caps=(180.0, 125.0, 95.0),
    rate_poles=(45.0, 42.0, 48.0),
    thrust_curve=(3.748, 1.091, -0.024),
    thrust_cap=5.0,
    latency=(0, 0, 0, 0),
    squash_blend=1.0,
)
STAGES = (
    Stage(0.00, 0, 0.75),
    Stage(0.25, 100, 0.70),
    Stage(0.50, 125, 0.50),
    Stage(0.75, 150, 0.30),
    Stage(1.00, 200, 0.20),
)


def lerp(start: float, end: float, alpha: float) -> float:
    return start + alpha * (end - start)


def plant_at(alpha: float) -> Plant:
    assert 0.0 <= alpha <= 1.0
    return Plant(
        max_rates=tuple(lerp(a, b, alpha) for a, b in zip(INCUMBENT.max_rates, DEPLOYMENT.max_rates)),
        accel_caps=tuple(lerp(a, b, alpha) for a, b in zip(INCUMBENT.accel_caps, DEPLOYMENT.accel_caps)),
        rate_poles=tuple(lerp(a, b, alpha) for a, b in zip(INCUMBENT.rate_poles, DEPLOYMENT.rate_poles)),
        thrust_curve=tuple(lerp(a, b, alpha) for a, b in zip(INCUMBENT.thrust_curve, DEPLOYMENT.thrust_curve)),
        thrust_cap=lerp(INCUMBENT.thrust_cap, DEPLOYMENT.thrust_cap, alpha),
        latency=tuple(round(lerp(a, b, alpha)) for a, b in zip(INCUMBENT.latency, DEPLOYMENT.latency)),
        squash_blend=alpha,
    )


def centered_range(low: float, high: float, alpha: float) -> list[float]:
    return [lerp(1.0, low, alpha), lerp(1.0, high, alpha)]


def start_rotation(alpha: float) -> list[float]:
    yaw = math.atan2(-0.059976, 10.737338)
    # Isaac/ENU convention used by Q2: positive pitch is nose-down.
    pitch = alpha * math.radians(17.8)
    return [
        math.cos(yaw / 2.0) * math.cos(pitch / 2.0),
        -math.sin(yaw / 2.0) * math.sin(pitch / 2.0),
        math.cos(yaw / 2.0) * math.sin(pitch / 2.0),
        math.sin(yaw / 2.0) * math.cos(pitch / 2.0),
    ]


#: Alpha at or above which actor-observation corruption is enabled during
#: training. This is a STEP, not part of the morph: it switches on Gaussian
#: noise of std 0.05 / 0.3 / 0.8 on gravity / gyro / velocity all at once (see
#: DroneRacerObservationsCfg in drone_racer/envs/q2_16gate.py). A 0.8 m/s
#: velocity step is a large change in the task, and stacking it on top of a
#: simultaneous plant change makes a failure at that rung un-attributable.
#: Raise above 1.0 to keep corruption off for the whole ladder and read the
#: plant morph on its own.
CORRUPTION_ALPHA = 0.5
#: Same idea for the latency-jitter step at 0.75.
JITTER_ALPHA = 0.75


def overrides(alpha: float, *, train: bool) -> list[str]:
    plant = plant_at(alpha)
    jitter = 1 if train and alpha >= JITTER_ALPHA else 0
    rate_ranges = [
        centered_range(0.90, 1.08, alpha),
        centered_range(0.90, 1.10, alpha),
        centered_range(0.90, 1.05, alpha),
    ]
    rotor_range = [lerp(1.0, 0.12, alpha), lerp(1.0, 0.23, alpha)]
    return [
        f"env.actions.control_action.max_body_rates={list(plant.max_rates)}",
        f"env.actions.control_action.rate_acc_caps={list(plant.accel_caps)}",
        f"env.actions.control_action.rate_poles={list(plant.rate_poles)}",
        f"env.actions.control_action.thrust_curve={list(plant.thrust_curve)}",
        f"env.actions.control_action.thrust_to_weight_max={plant.thrust_cap}",
        f"env.actions.control_action.action_latency_steps={list(plant.latency)}",
        f"env.actions.control_action.action_squash_blend={plant.squash_blend}",
        f"env.scene.robot.init_state.rot={start_rotation(alpha)}",
        f"env.actions.control_action.dr_action_latency_jitter=[{-jitter},{jitter}]",
        f"env.actions.control_action.dr_rate_gain_scale={rate_ranges}",
        f"env.actions.control_action.dr_t2w_scale={centered_range(0.92, 1.08, alpha)}",
        f"env.actions.control_action.dr_drag_coef_scale={centered_range(0.85, 1.15, alpha)}",
        f"env.actions.control_action.dr_inertia_scale={centered_range(0.90, 1.10, alpha)}",
        f"env.actions.control_action.dr_tau_up={rotor_range}",
        f"env.actions.control_action.dr_tau_down={rotor_range}",
        f"env.observations.policy.enable_corruption="
        f"{'true' if train and alpha >= CORRUPTION_ALPHA else 'false'}",
        f"env.rewards.action_bounds.weight={-5.0 * alpha}",
    ]


def newest_checkpoint(run: Path) -> Path:
    checkpoints = [path for path in run.glob("model_*.pt") if re.fullmatch(r"model_\d+\.pt", path.name)]
    assert checkpoints
    return max(checkpoints, key=lambda path: int(path.stem.split("_")[1]))


def evaluate(checkpoint: Path, stage: Stage, attempts: int) -> dict[str, object]:
    output = OUTPUT / f"alpha_{stage.alpha:.2f}.json"
    command = [
        *UV,
        "scripts/eval_pad_start.py",
        "--task", PLAY_TASK,
        "--checkpoint", str(checkpoint),
        "--num_envs", str(attempts),
        "--seed", str(100 + round(stage.alpha * 100)),
        "--json_out", str(output),
        *overrides(stage.alpha, train=False),
    ]
    subprocess.run(command, cwd=REPO, check=True)
    result = json.loads(output.read_text())
    assert isinstance(result, dict)
    return result


def train(checkpoint: Path, stage: Stage, num_envs: int, logger: str) -> Path:
    before = set(EXPERIMENT.iterdir())
    command = [
        *UV,
        "-u", "drone_racer/rl/rsl_rl/train.py",
        "--task", TRAIN_TASK,
        "--headless",
        "--num_envs", str(num_envs),
        "--seed", str(202608100 + round(stage.alpha * 100)),
        "--max_iterations", str(stage.iterations),
        "--checkpoint", str(checkpoint),
        "--weights-only",
        "--logger", logger,
        "--log_project_name", "q2-aigp-plant-morph",
        "--run_name", f"plant_morph_alpha_{stage.alpha:.2f}",
        "env.episode_length_s=30",
        "env.commands.target.pad_start_frac=0.25",
        *overrides(stage.alpha, train=True),
    ]
    subprocess.run(command, cwd=REPO, check=True)
    created = set(EXPERIMENT.iterdir()) - before
    assert len(created) == 1
    return newest_checkpoint(created.pop())


def verify_assumptions() -> None:
    assert plant_at(0.0) == INCUMBENT
    assert plant_at(1.0) == DEPLOYMENT
    assert [plant_at(stage.alpha).squash_blend for stage in STAGES] == [stage.alpha for stage in STAGES]
    assert abs(start_rotation(0.0)[2]) < 1e-12
    assert start_rotation(1.0)[2] > 0.15
    # The poles must actually reach the env, or every stage silently trains on
    # the task default (122/119.6/42.9) and the campaign proves nothing about
    # the measured plant. This is the failure the pole morph exists to prevent.
    assert any("rate_poles" in override for override in overrides(1.0, train=True))
    assert "rate_poles=[45.0, 42.0, 48.0]" in "".join(overrides(1.0, train=True))
    # Pole and transport delay describe the same lag; stacking both double-counts
    # it. The measured poles were fitted with no delay term, so the delay stays
    # at zero for the whole morph.
    assert all(plant_at(stage.alpha).latency == (0, 0, 0, 0) for stage in STAGES)
    # Each axis moves monotonically toward its own target and never overshoots.
    # Note the axes do NOT move the same way: roll and pitch slow sharply
    # (122 -> 45, 119.6 -> 42) while yaw speeds up slightly (42.9 -> 48), so a
    # blanket "the drone gets slower" assertion would be false.
    poles = [plant_at(stage.alpha).rate_poles for stage in STAGES]
    for axis, (start, end) in enumerate(zip(INCUMBENT.rate_poles, DEPLOYMENT.rate_poles)):
        series = [step[axis] for step in poles]
        assert series[0] == start and series[-1] == end
        deltas = [later - earlier for earlier, later in zip(series, series[1:])]
        assert all(d <= 1e-9 for d in deltas) or all(d >= -1e-9 for d in deltas)
        assert min(start, end) - 1e-9 <= min(series) <= max(series) <= max(start, end) + 1e-9


def main() -> int:
    # overrides() reads these at module scope, so the CLI rebinds them there.
    global CORRUPTION_ALPHA, JITTER_ALPHA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--eval-attempts", type=int, default=64)
    parser.add_argument("--start-alpha", type=float, default=0.0)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--stop-on-regression",
        action="store_true",
        help="halt at the first rung below its threshold (the old assert behaviour)",
    )
    parser.add_argument(
        "--corruption-alpha",
        type=float,
        default=CORRUPTION_ALPHA,
        help=(
            "alpha at which observation corruption switches on during training; "
            "pass 2.0 to keep it off for the whole ladder and read the plant "
            "morph without that step change confounding it"
        ),
    )
    parser.add_argument(
        "--jitter-alpha",
        type=float,
        default=JITTER_ALPHA,
        help="alpha at which action-latency jitter switches on (2.0 disables)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help=(
            "override every stage's iteration count. With --start-alpha 1.0 this "
            "trains straight at the deployment plant for a chosen budget, which "
            "is the test the ladder cannot give you: each rung trains from the "
            "previous rung's checkpoint, so a rung that loses completion hands "
            "its damage to the next one and the ladder measures the compounded "
            "loss rather than the plant"
        ),
    )
    # setup.sh does not install wandb -- it is in the optional [tracking] extra
    # -- so the wandb default fails on a freshly built venv with a
    # ModuleNotFoundError raised from inside rsl_rl, several frames away from
    # anything that mentions logging. tensorboard needs no account and is
    # already present.
    parser.add_argument(
        "--logger",
        choices=("wandb", "tensorboard", "neptune"),
        default="wandb",
        help="training logger; use tensorboard when wandb is not installed",
    )
    args = parser.parse_args()
    CORRUPTION_ALPHA = float(args.corruption_alpha)
    JITTER_ALPHA = float(args.jitter_alpha)
    assert args.checkpoint.is_file()
    assert args.num_envs > 0
    assert args.eval_attempts > 0
    verify_assumptions()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    EXPERIMENT.mkdir(parents=True, exist_ok=True)

    checkpoint = args.checkpoint.resolve()
    ladder: list[dict[str, object]] = []
    for stage in STAGES:
        if stage.alpha < args.start_alpha:
            continue
        if args.iterations is not None:
            stage = replace(stage, iterations=int(args.iterations))
        if stage.iterations:
            checkpoint = train(checkpoint, stage, args.num_envs, args.logger)
        result = evaluate(checkpoint, stage, args.eval_attempts)
        completion = float(result["frac_complete"])
        met = completion >= stage.minimum_completion
        ladder.append(
            {
                "alpha": stage.alpha,
                "completion": completion,
                "minimum_completion": stage.minimum_completion,
                "met": met,
                "mean_gates": result.get("mean_gates"),
                "action_violation_fraction": result.get("action_violation_fraction"),
                "action_abs_max": result.get("action_abs_max"),
                "checkpoint": str(checkpoint),
            }
        )
        flag = "ok" if met else "BELOW THRESHOLD"
        print(
            f"alpha={stage.alpha:.2f} completion={completion:.3f} "
            f"(min {stage.minimum_completion:.2f}) {flag} checkpoint={checkpoint}",
            flush=True,
        )
        if args.stop_on_regression and not met:
            print("  stopping: --stop-on-regression is set", flush=True)
            break
        if args.preflight_only:
            break

    # A single rung says almost nothing here: every rung moves nine plant and
    # reward parameters at once, so one miss does not identify which one hurt.
    # The SHAPE of the curve does -- a graceful slope means the policy is
    # adapting and the ladder is merely tuned optimistically, while a cliff
    # means the plant change is outside what a morph can carry.
    summary = OUTPUT / "ladder.json"
    summary.write_text(json.dumps(ladder, indent=2) + "\n")
    print(f"\nladder ({summary}):")
    print(f"{'alpha':>7}{'completion':>12}{'min':>7}{'mean_gates':>12}{'act_viol':>10}")
    for row in ladder:
        gates = row["mean_gates"]
        violation = row["action_violation_fraction"]
        print(
            f"{row['alpha']:>7.2f}{row['completion']:>12.3f}"
            f"{row['minimum_completion']:>7.2f}"
            f"{'' if gates is None else f'{float(gates):>12.2f}'}"
            f"{'' if violation is None else f'{float(violation):>10.1%}'}"
            + ("" if row["met"] else "   <- below")
        )
    missed = [row for row in ladder if not row["met"]]
    if missed:
        print(f"\n{len(missed)} of {len(ladder)} rungs below threshold.")
    # Only the endpoint decides pass/fail: it is the plant the policy has to fly.
    final = ladder[-1] if ladder else None
    if final is not None and final["alpha"] == 1.0 and not final["met"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
