#!/usr/bin/env python3
"""Gate a function-preserving PPO teacher through the AIGP plant contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO / "vendor/env_isaaclab5/bin/python"
UV = ("uv", "run", "--no-project", str(PYTHON))
TRAIN_TASK = "Isaac-Drone-Racer-Q2-Plant-Morph-v1"
PLAY_TASK = "Isaac-Drone-Racer-Q2-Plant-Morph-Play-v1"
EXPERIMENT = REPO / "logs/rsl_rl/drone_racer_q2_plant_morph"
OUTPUT = REPO / "outputs/plant_morph"
RELEASE_MARKER = REPO / "campaign_release.json"
OBSOLETE_PID = 2189153


@dataclass(frozen=True)
class Plant:
    max_rates: tuple[float, float, float]
    rate_poles: tuple[float, float, float]
    accel_caps: tuple[float, float, float]
    thrust_curve: tuple[float, float, float]
    thrust_cap: float
    latency: tuple[int, int, int, int]
    squash_blend: float


@dataclass(frozen=True)
class SafetyGate:
    min_completion: float
    max_collision: float
    max_floor: float
    max_action_violation: float


@dataclass(frozen=True)
class Stage:
    alpha: float
    iterations: int
    safety_interval: int
    safety_gate: SafetyGate


INCUMBENT_SAFETY = SafetyGate(
    min_completion=49.0 / 64.0,
    max_collision=0.09375,
    max_floor=0.078125,
    max_action_violation=0.18092114277884352,
)
LOWER_SHOCK_SAFETY = SafetyGate(
    min_completion=49.0 / 64.0,
    max_collision=0.09000,
    max_floor=0.07000,
    max_action_violation=0.18000,
)


INCUMBENT = Plant(
    max_rates=(3.0, 3.0, 3.0),
    rate_poles=(122.0, 119.6, 42.9),
    accel_caps=(165.3, 114.6, 87.4),
    thrust_curve=(7.435, 1.537, -0.024),
    thrust_cap=8.0,
    latency=(0, 0, 0, 0),
    squash_blend=0.0,
)
DEPLOYMENT = Plant(
    max_rates=(1.65, 1.65, 1.30),
    # The causal excitation campaign separates transport delay from the inner
    # loop. Do not fold held commands back into a slow apparent pole: the
    # direct 39/34/39 fit plus 40 Hz policy step produced ~0 gates.
    rate_poles=(122.0, 119.6, 42.9),
    accel_caps=(180.0, 125.0, 95.0),
    thrust_curve=(3.748, 1.091, -0.024),
    thrust_cap=5.0,
    latency=(3, 3, 2, 3),
    squash_blend=1.0,
)
NATIVE_RATE_GAIN_RANGES = (
    (0.8854536550253278, 1.0405462542065351),
    (0.9644755031719890, 1.0460510127319516),
    (0.8902990423747437, 1.0595268079219595),
)
NATIVE_T2W_RANGE = (0.9149786875598444, 1.1138847538342882)

#: Alpha at or above which actor-observation corruption is enabled during
#: training. This is a STEP, not part of the morph: it switches on Gaussian
#: noise of std 0.05 / 0.3 / 0.8 on gravity / gyro / velocity all at once (see
#: DroneRacerObservationsCfg in drone_racer/envs/q2_16gate.py). A 0.8 m/s
#: velocity step is a large change in the task, and stacking it on top of a
#: simultaneous plant change makes a failure at that rung un-attributable.
#: Raise above 1.0 to keep corruption off for the whole ladder and read the
#: plant morph on its own. (Ported from grant-q2-policy-runs-22s e67b030.)
CORRUPTION_ALPHA = 0.5
#: Same idea for the latency-jitter step at 0.75.
JITTER_ALPHA = 0.75

AIGP_WIRE_SIGNS = (-1.0, 1.0, 1.0)

STAGES = (
    Stage(0.00, 0, 0, INCUMBENT_SAFETY),
    Stage(0.125, 64, 16, LOWER_SHOCK_SAFETY),
    Stage(0.25, 100, 25, LOWER_SHOCK_SAFETY),
    Stage(0.50, 125, 25, LOWER_SHOCK_SAFETY),
    Stage(0.75, 150, 25, LOWER_SHOCK_SAFETY),
    Stage(1.00, 200, 25, LOWER_SHOCK_SAFETY),
)


def lerp(start: float, end: float, alpha: float) -> float:
    return start + alpha * (end - start)


def latency_at(alpha: float) -> tuple[int, int, int, int]:
    """Ramp transport delay without rounding the lower-shock stage to zero."""
    assert 0.0 <= alpha <= 1.0
    return tuple(
        0 if alpha == 0.0 else math.ceil(alpha * endpoint)
        for endpoint in DEPLOYMENT.latency
    )


def plant_at(alpha: float) -> Plant:
    assert 0.0 <= alpha <= 1.0
    return Plant(
        max_rates=tuple(
            lerp(a, b, alpha) for a, b in zip(INCUMBENT.max_rates, DEPLOYMENT.max_rates)
        ),
        rate_poles=tuple(
            lerp(a, b, alpha)
            for a, b in zip(INCUMBENT.rate_poles, DEPLOYMENT.rate_poles)
        ),
        accel_caps=tuple(
            lerp(a, b, alpha)
            for a, b in zip(INCUMBENT.accel_caps, DEPLOYMENT.accel_caps)
        ),
        thrust_curve=tuple(
            lerp(a, b, alpha)
            for a, b in zip(INCUMBENT.thrust_curve, DEPLOYMENT.thrust_curve)
        ),
        thrust_cap=lerp(INCUMBENT.thrust_cap, DEPLOYMENT.thrust_cap, alpha),
        latency=latency_at(alpha),
        squash_blend=alpha,
    )


def centered_range(low: float, high: float, alpha: float) -> list[float]:
    return [lerp(1.0, low, alpha), lerp(1.0, high, alpha)]


def stage_summary_path(stage: Stage, phase: str) -> Path:
    return OUTPUT / f"{stage_label(stage.alpha)}_{phase}.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def exclusive_lock(path: Path, *, owner: str) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"lock already held: {path}") from exc
    try:
        os.write(fd, (owner + "\n").encode("utf-8"))
        os.fsync(fd)
        yield
    finally:
        os.close(fd)
        path.unlink(missing_ok=True)


def stage_metrics(summary: dict[str, object]) -> dict[str, float]:
    termination = summary.get("termination_fraction")
    if not isinstance(termination, dict):
        raise TypeError("summary is missing termination_fraction")
    missing = [key for key in ("collision", "floor") if key not in termination]
    if missing:
        raise TypeError(f"summary is missing termination terms: {missing}")
    return {
        "completion": float(summary["frac_complete"]),
        "collision": float(termination["collision"]),
        "floor": float(termination["floor"]),
        "action_violation": float(summary["action_violation_fraction"]),
    }


def stage_is_accepted(summary: dict[str, object], safety_gate: SafetyGate) -> bool:
    metrics = stage_metrics(summary)
    return (
        metrics["completion"] >= safety_gate.min_completion
        and metrics["collision"] <= safety_gate.max_collision
        and metrics["floor"] <= safety_gate.max_floor
        and metrics["action_violation"] <= safety_gate.max_action_violation
    )


def describe_stage_result(summary: dict[str, object], safety_gate: SafetyGate) -> str:
    metrics = stage_metrics(summary)
    return (
        f"completion={metrics['completion']:.6f} "
        f"collision={metrics['collision']:.6f} "
        f"floor={metrics['floor']:.6f} "
        f"action_violation={metrics['action_violation']:.6f} "
        f"gate>={safety_gate.min_completion:.6f}/"
        f"<={safety_gate.max_collision:.6f}/"
        f"{safety_gate.max_floor:.6f}/"
        f"{safety_gate.max_action_violation:.6f}"
    )


def stage_label(alpha: float) -> str:
    return f"alpha_{alpha:g}"


def safety_chunks(stage: Stage) -> list[tuple[int, int]]:
    """Return bounded (chunk iterations, cumulative boundary) pairs."""
    if stage.iterations == 0:
        return []
    assert stage.safety_interval > 0
    chunks: list[tuple[int, int]] = []
    completed = 0
    while completed < stage.iterations:
        chunk = min(stage.safety_interval, stage.iterations - completed)
        completed += chunk
        chunks.append((chunk, completed))
    return chunks


def start_rotation(alpha: float) -> list[float]:
    yaw = math.atan2(-0.059976, 10.737338)
    # Isaac/ENU convention used by this task: positive pitch is nose-down.
    # Matches the spawn attitude q2_16gate.post_init_q2 builds for the same
    # pad (grant-q2-policy-runs-22s d6a85e9); mainline had the sign flipped,
    # which tilted the morph start nose-UP away from the trained attitude.
    pitch = alpha * math.radians(17.8)
    return [
        math.cos(yaw / 2.0) * math.cos(pitch / 2.0),
        -math.sin(yaw / 2.0) * math.sin(pitch / 2.0),
        math.cos(yaw / 2.0) * math.sin(pitch / 2.0),
        math.sin(yaw / 2.0) * math.cos(pitch / 2.0),
    ]


def overrides(alpha: float, *, train: bool) -> list[str]:
    plant = plant_at(alpha)
    jitter = 1 if train and alpha >= JITTER_ALPHA else 0
    rate_ranges = [
        centered_range(low, high, alpha) for low, high in NATIVE_RATE_GAIN_RANGES
    ]
    rotor_range = [lerp(1.0, 0.12, alpha), lerp(1.0, 0.23, alpha)]
    return [
        f"env.actions.control_action.max_body_rates={list(plant.max_rates)}",
        f"env.actions.control_action.rate_poles={list(plant.rate_poles)}",
        f"env.actions.control_action.rate_acc_caps={list(plant.accel_caps)}",
        f"env.actions.control_action.thrust_curve={list(plant.thrust_curve)}",
        f"env.actions.control_action.thrust_to_weight_max={plant.thrust_cap}",
        f"env.actions.control_action.action_latency_steps={list(plant.latency)}",
        f"env.actions.control_action.action_squash_blend={plant.squash_blend}",
        f"env.actions.control_action.command_hold_probability={0.03 * alpha if train else 0.0}",
        "env.actions.control_action.command_hold_steps=[1,4]",
        f"env.scene.robot.init_state.rot={start_rotation(alpha)}",
        f"env.actions.control_action.dr_action_latency_jitter=[{-jitter},{jitter}]",
        f"env.actions.control_action.dr_rate_gain_scale={rate_ranges}",
        f"env.actions.control_action.dr_t2w_scale={centered_range(*NATIVE_T2W_RANGE, alpha)}",
        f"env.actions.control_action.dr_drag_coef_scale={centered_range(0.85, 1.15, alpha)}",
        f"env.actions.control_action.dr_inertia_scale={centered_range(0.90, 1.10, alpha)}",
        f"env.actions.control_action.dr_tau_up={rotor_range}",
        f"env.actions.control_action.dr_tau_down={rotor_range}",
        f"env.observations.policy.enable_corruption={'true' if train and alpha >= CORRUPTION_ALPHA else 'false'}",
        f"env.rewards.action_bounds.weight={-5.0 * alpha}",
    ]


def newest_checkpoint(run: Path) -> Path:
    checkpoints = [
        path
        for path in run.glob("model_*.pt")
        if re.fullmatch(r"model_\d+\.pt", path.name)
    ]
    assert checkpoints
    return max(checkpoints, key=lambda path: int(path.stem.split("_")[1]))


def evaluate(
    checkpoint: Path, stage: Stage, attempts: int, phase: str
) -> dict[str, object]:
    output = stage_summary_path(stage, phase)
    command = [
        *UV,
        "scripts/eval_pad_start.py",
        "--task",
        PLAY_TASK,
        "--checkpoint",
        str(checkpoint),
        "--num_envs",
        str(attempts),
        "--seed",
        str(100 + round(stage.alpha * 1000)),
        "--json_out",
        str(output),
        *overrides(stage.alpha, train=False),
    ]
    owner = (
        f"pid={os.getpid()} stage={stage_label(stage.alpha)} checkpoint={checkpoint}"
    )
    with exclusive_lock(OUTPUT / ".eval.lock", owner=owner):
        subprocess.run(command, cwd=REPO, check=True)
    result = json.loads(output.read_text())
    assert isinstance(result, dict)
    result["campaign_receipt"] = {
        "checkpoint_sha256": sha256(checkpoint),
        "stage": stage_label(stage.alpha),
        "phase": phase,
        "attempts": attempts,
        "seed": 100 + round(stage.alpha * 1000),
        "deterministic": True,
        "wire_signs_applied_in_isaac": False,
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    output.with_suffix(".sha256").write_text(sha256(output) + "\n")
    return result


def train(
    checkpoint: Path,
    stage: Stage,
    num_envs: int,
    iterations: int,
    boundary: int,
) -> Path:
    before = set(EXPERIMENT.iterdir())
    command = [
        *UV,
        "-u",
        "drone_racer/rl/rsl_rl/train.py",
        "--task",
        TRAIN_TASK,
        "--headless",
        "--num_envs",
        str(num_envs),
        "--seed",
        str(202608100 + round(stage.alpha * 100)),
        "--max_iterations",
        str(iterations),
        "--checkpoint",
        str(checkpoint),
        "--weights-only",
        "--logger",
        "wandb",
        "--log_project_name",
        "q2-aigp-plant-morph",
        "--run_name",
        f"plant_morph_{stage_label(stage.alpha)}_boundary_{boundary:04d}",
        "env.decimation=4",
        "env.sim.render_interval=4",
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
    assert [plant_at(stage.alpha).squash_blend for stage in STAGES] == [
        stage.alpha for stage in STAGES
    ]
    assert STAGES[1].alpha == 0.125
    assert STAGES[1].iterations == 64
    assert STAGES[1].safety_interval == 16
    assert STAGES[1].safety_gate.max_collision < INCUMBENT_SAFETY.max_collision
    assert STAGES[1].safety_gate.max_floor < INCUMBENT_SAFETY.max_floor
    assert (
        STAGES[1].safety_gate.max_action_violation
        < INCUMBENT_SAFETY.max_action_violation
    )
    assert abs(start_rotation(0.0)[2]) < 1e-12
    assert start_rotation(1.0)[2] < -0.15
    assert latency_at(0.0) == (0, 0, 0, 0)
    assert latency_at(0.125) == (1, 1, 1, 1)
    assert latency_at(1.0) == DEPLOYMENT.latency
    assert AIGP_WIRE_SIGNS == (-1.0, 1.0, 1.0)
    assert not any("sign" in value.lower() for value in overrides(1.0, train=False))


def verify_checkpoint_contract(checkpoint: Path) -> None:
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    assert state["actor.0.weight"].shape == (512, 33)
    assert state["actor.8.weight"].shape == (4, 512)
    assert float(state["actor_obs_normalizer.count"]) == 629352208.0
    assert not any("memory" in key or "rnn" in key for key in state)


def verify_release(
    checkpoint: Path, num_envs: int, eval_attempts: int, start_alpha: float
) -> None:
    marker = json.loads(RELEASE_MARKER.read_text())
    checkpoint_sha256 = sha256(checkpoint)
    assert marker == {
        **marker,
        "schema": "q2_ppo_campaign_release_v1",
        "released": True,
        "checkpoint_sha256": checkpoint_sha256,
        "num_envs": num_envs,
        "eval_attempts": eval_attempts,
        "start_alpha": start_alpha,
        "auth60_active": False,
        "gpu1_owner_active": False,
        "obsolete_pid_2189153_absent": True,
    }
    assert not Path(f"/proc/{OBSOLETE_PID}").exists()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--eval-attempts", type=int, default=64)
    parser.add_argument("--start-alpha", type=float, default=0.0)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    assert args.checkpoint.is_file()
    assert args.num_envs > 0
    assert args.eval_attempts > 0
    verify_assumptions()
    verify_checkpoint_contract(args.checkpoint)
    verify_release(
        args.checkpoint, args.num_envs, args.eval_attempts, args.start_alpha
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    EXPERIMENT.mkdir(parents=True, exist_ok=True)

    checkpoint = args.checkpoint.resolve()
    initial_checkpoint = checkpoint
    with exclusive_lock(
        OUTPUT / ".campaign.lock",
        owner=f"pid={os.getpid()} checkpoint={checkpoint}",
    ):
        campaign_rejected = False
        accepted_chunks: list[dict[str, object]] = []
        rejection: dict[str, object] | None = None
        for stage in STAGES:
            if stage.alpha < args.start_alpha:
                continue
            baseline = evaluate(checkpoint, stage, args.eval_attempts, "baseline")
            print(
                f"baseline {stage_label(stage.alpha)} "
                f"{describe_stage_result(baseline, stage.safety_gate)}",
                flush=True,
            )
            if not stage_is_accepted(baseline, stage.safety_gate):
                raise AssertionError(
                    f"baseline failed safety gate at {stage_label(stage.alpha)}"
                )
            if args.preflight_only:
                break
            if stage.iterations == 0:
                continue
            for chunk, boundary in safety_chunks(stage):
                candidate = train(checkpoint, stage, args.num_envs, chunk, boundary)
                result = evaluate(
                    candidate,
                    stage,
                    args.eval_attempts,
                    f"candidate_{boundary:04d}",
                )
                print(
                    f"candidate {stage_label(stage.alpha)} boundary={boundary} "
                    f"{describe_stage_result(result, stage.safety_gate)}",
                    flush=True,
                )
                if not stage_is_accepted(result, stage.safety_gate):
                    print(
                        f"rollback {stage_label(stage.alpha)} boundary={boundary} "
                        f"to {checkpoint} after failed safety gate",
                        flush=True,
                    )
                    campaign_rejected = True
                    rejection = {
                        "stage": stage_label(stage.alpha),
                        "boundary": boundary,
                        "candidate": str(candidate),
                        "candidate_sha256": sha256(candidate),
                        "rollback_checkpoint": str(checkpoint),
                        "rollback_checkpoint_sha256": sha256(checkpoint),
                    }
                    break
                checkpoint = candidate
                accepted_chunks.append(
                    {
                        "stage": stage_label(stage.alpha),
                        "boundary": boundary,
                        "checkpoint": str(checkpoint),
                        "checkpoint_sha256": sha256(checkpoint),
                    }
                )
            if campaign_rejected:
                break
        result = {
            "schema": "q2_ppo_plant_morph_result_v1",
            "initial_checkpoint": str(initial_checkpoint),
            "initial_checkpoint_sha256": sha256(initial_checkpoint),
            "final_accepted_checkpoint": str(checkpoint),
            "final_accepted_checkpoint_sha256": sha256(checkpoint),
            "accepted_chunks": accepted_chunks,
            "rejection": rejection,
            "all_stages_accepted": not campaign_rejected and not args.preflight_only,
            "zero_shot_export_eligible": not campaign_rejected
            and not args.preflight_only,
            "success_definition": "ordered_17_of_17_twice_with_finish_flag",
            "isaac_metrics_are_transfer_success": False,
        }
        result_path = OUTPUT / "campaign_result.json"
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        result_path.with_suffix(".sha256").write_text(sha256(result_path) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
