#!/usr/bin/env python3
"""Summarize command and attitude-rate envelopes across every Q2 human lap."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = REPO / "datasets/q2_runsx11/q2data3"
AXES = ("roll", "pitch", "yaw")


@dataclass(frozen=True)
class Lap:
    name: str
    time_s: np.ndarray
    command: np.ndarray
    euler: np.ndarray
    collisions: np.ndarray
    active_gate: np.ndarray


def load_lap(path: Path) -> Lap:
    rows: list[dict[str, Any]] = [
        json.loads(line) for line in path.read_text().splitlines()
    ]
    assert len(rows) > 3
    return Lap(
        name=path.parent.name,
        time_s=np.asarray([row["t"] for row in rows], dtype=np.float64),
        command=np.asarray(
            [
                [
                    row["cmd"]["rr"],
                    row["cmd"]["pr"],
                    row["cmd"]["yr"],
                    row["cmd"]["thr"],
                ]
                for row in rows
            ],
            dtype=np.float64,
        ),
        euler=np.asarray(
            [
                [row["att"]["roll"], row["att"]["pitch"], row["att"]["yaw"]]
                for row in rows
            ],
            dtype=np.float64,
        ),
        collisions=np.asarray([row["collisions"] for row in rows], dtype=np.int64),
        active_gate=np.asarray(
            [row["race"]["active_gate_index"] for row in rows], dtype=np.int64
        ),
    )


def body_rates(lap: Lap) -> np.ndarray:
    """Estimate FRD body rates from 30 Hz ZYX Euler telemetry.

    This is an envelope estimate, not a bandwidth fit. Differentiation and the
    video-rate sampling cannot resolve the simulator's millisecond inner loop.
    """
    unwrapped = np.unwrap(lap.euler, axis=0)
    derivatives = np.gradient(unwrapped, lap.time_s, axis=0)
    roll, pitch = lap.euler[:, 0], lap.euler[:, 1]
    roll_dot, pitch_dot, yaw_dot = derivatives.T
    return np.column_stack(
        [
            roll_dot - yaw_dot * np.sin(pitch),
            pitch_dot * np.cos(roll) + yaw_dot * np.sin(roll) * np.cos(pitch),
            -pitch_dot * np.sin(roll) + yaw_dot * np.cos(roll) * np.cos(pitch),
        ]
    )


def quantiles(values: np.ndarray) -> dict[str, float]:
    absolute = np.abs(values)
    return {
        "p50": float(np.quantile(absolute, 0.50)),
        "p90": float(np.quantile(absolute, 0.90)),
        "p99": float(np.quantile(absolute, 0.99)),
        "p999": float(np.quantile(absolute, 0.999)),
        "max": float(absolute.max()),
    }


def summarize(laps: list[Lap]) -> dict[str, Any]:
    per_lap: list[dict[str, Any]] = []
    all_commands: list[np.ndarray] = []
    all_rates: list[np.ndarray] = []
    for lap in laps:
        rates = body_rates(lap)
        finite = np.isfinite(rates).all(axis=1)
        moving = (np.abs(lap.command[:, :3]).max(axis=1) > 0.01) | (
            lap.command[:, 3] > 0.11
        )
        valid = finite & moving
        commands = lap.command[valid]
        rates = rates[valid]
        all_commands.append(commands)
        all_rates.append(rates)
        per_lap.append(
            {
                "name": lap.name,
                "samples": int(valid.sum()),
                "duration_s": float(lap.time_s[-1] - lap.time_s[0]),
                "max_gate_credit": int(lap.active_gate.max()),
                "collision_delta": int(lap.collisions[-1] - lap.collisions[0]),
                "command_abs_max_rad_s": commands[:, :3].__abs__().max(axis=0).tolist(),
                "estimated_rate_abs_p99_rad_s": np.quantile(
                    np.abs(rates), 0.99, axis=0
                ).tolist(),
                "thrust_command_range": [
                    float(commands[:, 3].min()),
                    float(commands[:, 3].max()),
                ],
            }
        )
    commands = np.concatenate(all_commands)
    rates = np.concatenate(all_rates)
    return {
        "scope": {
            "laps": len(laps),
            "samples": len(commands),
            "duration_s": float(sum(lap.time_s[-1] - lap.time_s[0] for lap in laps)),
            "warning": "Attitude-derived rates are a 30 Hz envelope estimate, not an inner-loop identification.",
        },
        "command_rad_s": {
            axis: quantiles(commands[:, index]) for index, axis in enumerate(AXES)
        },
        "estimated_body_rate_rad_s": {
            axis: quantiles(rates[:, index]) for index, axis in enumerate(AXES)
        },
        "thrust_command": quantiles(commands[:, 3]),
        "thrust_command_signed_range": [
            float(commands[:, 3].min()),
            float(commands[:, 3].max()),
        ],
        "per_lap": per_lap,
    }


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Q2 human control envelope",
        "",
        (
            f"Scope: {report['scope']['laps']} laps, {report['scope']['samples']} moving "
            f"samples, {report['scope']['duration_s']:.1f} seconds."
        ),
        "",
        "> Attitude-derived body rates are a 30 Hz envelope estimate. They do not identify the millisecond inner loop.",
        "",
        "| Signal | p50 | p90 | p99 | p99.9 | max |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group in ("command_rad_s", "estimated_body_rate_rad_s"):
        for axis in AXES:
            values = report[group][axis]
            lines.append(
                f"| {group}/{axis} | {values['p50']:.3f} | {values['p90']:.3f} | "
                f"{values['p99']:.3f} | {values['p999']:.3f} | {values['max']:.3f} |"
            )
    thrust = report["thrust_command"]
    lines.append(
        f"| thrust command | {thrust['p50']:.3f} | {thrust['p90']:.3f} | "
        f"{thrust['p99']:.3f} | {thrust['p999']:.3f} | {thrust['max']:.3f} |"
    )
    lines.extend(
        [
            "",
            "| Lap | Duration | Gate credit | Collision delta | Command max R/P/Y | Rate p99 R/P/Y | Thrust range |",
            "| --- | ---: | ---: | ---: | --- | --- | --- |",
        ]
    )
    for lap in report["per_lap"]:
        command = "/".join(f"{value:.2f}" for value in lap["command_abs_max_rad_s"])
        rate = "/".join(f"{value:.2f}" for value in lap["estimated_rate_abs_p99_rad_s"])
        thrust_range = "/".join(f"{value:.3f}" for value in lap["thrust_command_range"])
        lines.append(
            f"| {lap['name']} | {lap['duration_s']:.2f}s | {lap['max_gate_credit']} | "
            f"{lap['collision_delta']} | {command} | {rate} | {thrust_range} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument(
        "--json-out", type=Path, default=REPO / "outputs/human_control_envelope.json"
    )
    parser.add_argument(
        "--markdown-out", type=Path, default=REPO / "docs/human_control_envelope.md"
    )
    args = parser.parse_args()
    paths = sorted(args.runs.glob("good_*/frames.jsonl"))
    assert len(paths) == 11, paths
    report = summarize([load_lap(path) for path in paths])
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    args.markdown_out.write_text(markdown(report))
    print(json.dumps(report["scope"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
