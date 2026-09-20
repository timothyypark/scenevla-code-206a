# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Identify the physical closed rate loop, without cascading an actuator model.

Whole-flight training/validation separation matches the motor campaign. Inputs
are causal held setpoints. The fitted delay includes firmware and telemetry
filtering; it must not be added again as a separately identified motor delay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from drone_racer.dynamics.fit_motor_response import TRAIN, VALIDATION, load
from scipy.signal import lfilter

DT = 0.002
TAUS = np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80]) * 0.001
DELAYS = np.arange(0, 0.0401, DT)


def windows(
    data: dict[str, np.ndarray], axis: int, duration: float
) -> dict[str, np.ndarray]:
    clock = data["time_s"]
    grid = np.arange(0.2, clock[-1] - duration - 0.2, duration)[:, None]
    grid = grid + np.arange(0, duration + DT / 2, DT)[None]
    indices = (np.searchsorted(clock, grid, side="right") - 1).clip(0, len(clock) - 2)
    target = data["setpoint_rad_s"][indices, axis]
    observed = np.interp(grid, clock, data["gyro_rad_s"][:, axis])
    powered = data["rotor_speed_rad_s"][indices].min((1, 2)) > 250
    contiguous = (clock[indices + 1] - clock[indices]).max(1) < 0.003
    excited = (target.std(1) > 0.2) & (observed.std(1) > 0.2)
    keep = powered & contiguous & excited
    return {
        "clock": clock,
        "target": data["setpoint_rad_s"][:, axis],
        "grid": grid[keep],
        "observed": observed[keep],
    }


def response(
    data: dict[str, np.ndarray], tau: float, delay: float
) -> tuple[np.ndarray, np.ndarray]:
    # Integrate using the setpoint held at the beginning of each interval.
    indices = (
        np.searchsorted(data["clock"], data["grid"][:, :-1] - delay, side="right") - 1
    ).clip(0)
    held = data["target"][indices]
    pole = np.exp(-DT / tau) if tau else 0.0
    driven = lfilter([1 - pole], [1, -pole], held, axis=1)
    initial = data["observed"][:, :1] * pole ** np.arange(1, held.shape[1] + 1)[None]
    return driven, initial


def fit(datasets: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    assert all(len(data["grid"]) > 0 for data in datasets), (
        "insufficient excited training data"
    )
    candidates = []
    for tau in TAUS:
        for delay in DELAYS:
            predictions = [
                response(data, float(tau), float(delay)) for data in datasets
            ]
            # Each whole flight has equal weight despite different window counts.
            numerator = sum(
                np.mean(driven * (data["observed"][:, 1:] - initial))
                for data, (driven, initial) in zip(datasets, predictions)
            )
            denominator = sum(np.mean(driven**2) for driven, _ in predictions)
            gain = float(np.clip(numerator / denominator, 0.5, 1.5))
            mse = np.mean(
                [
                    np.mean((gain * driven + initial - data["observed"][:, 1:]) ** 2)
                    for data, (driven, initial) in zip(datasets, predictions)
                ]
            )
            candidates.append(
                {
                    "tau_s": float(tau),
                    "delay_s": float(delay),
                    "gain": gain,
                    "rmse_rad_s": float(np.sqrt(mse)),
                }
            )
    candidates.sort(key=lambda candidate: candidate["rmse_rad_s"])
    best = candidates[0]
    close = [c for c in candidates if c["rmse_rad_s"] <= best["rmse_rad_s"] * 1.05]
    return {
        **best,
        "windows_per_flight": [len(data["grid"]) for data in datasets],
        "near_optimal_5percent_ranges": {
            key: [min(c[key] for c in close), max(c[key] for c in close)]
            for key in ["tau_s", "delay_s", "gain"]
        },
        "search_boundary": best["tau_s"] in (TAUS[0], TAUS[-1])
        or best["delay_s"] in (DELAYS[0], DELAYS[-1]),
    }


def evaluate(data: dict[str, np.ndarray], model: dict[str, Any]) -> dict[str, Any]:
    if not len(data["grid"]):
        return {
            "windows": 0,
            "available": False,
            "reason": "no powered, contiguous, excited windows at this duration",
        }
    driven, initial = response(data, model["tau_s"], model["delay_s"])
    truth = data["observed"][:, 1:]
    error = model["gain"] * driven + initial - truth
    # Window bootstrap does not pretend to estimate between-flight uncertainty.
    window_mse = np.mean(error**2, axis=1)
    rng = np.random.default_rng(20260920)
    bootstrap = np.sqrt(
        window_mse[rng.integers(len(window_mse), size=(2000, len(window_mse)))].mean(1)
    )
    return {
        "windows": len(truth),
        "rmse_rad_s": float(np.sqrt(np.mean(error**2))),
        "window_bootstrap_95percent_rmse": np.percentile(
            bootstrap, [2.5, 97.5]
        ).tolist(),
        "p95_abs_error_rad_s": float(np.percentile(np.abs(error), 95)),
        "observed_std_rad_s": float(truth.std()),
        "r_squared": float(1 - np.sum(error**2) / np.sum((truth - truth.mean()) ** 2)),
        "setpoint_abs_p99_max_rad_s": np.percentile(
            np.abs(data["target"]), [99, 100]
        ).tolist(),
    }


def run(directory: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    training = [load(directory / f"{name}.npz") for name in TRAIN]
    datasets = [[windows(data, axis, 2.0) for axis in range(3)] for data in training]
    pooled = [fit([flight[axis] for flight in datasets]) for axis in range(3)]
    per_flight = {
        name: [fit([data]) for data in flight] for name, flight in zip(TRAIN, datasets)
    }
    candidate = {
        "scope": "effective physical firmware closed-loop setpoint-to-gyro response; alternative to motor plant, never cascaded",
        "sample_dt_s": DT,
        "training_flights": list(TRAIN),
        "validation_flight": VALIDATION,
        "reserved_flight": "step_response",
        "pooled_axes": pooled,
        "paired_episode_models": per_flight,
        "source_hashes": {
            name: hashlib.sha256((directory / f"{name}.npz").read_bytes()).hexdigest()
            for name in TRAIN
        },
        "limitations": [
            "Delay includes firmware and telemetry filtering, not separately measured transport",
            "Search ridge ranges are identifiability diagnostics, not confidence intervals",
            "No out-of-excitation-envelope or full-flight position accuracy claim",
            "Do not add a motor lag below this closed-loop surrogate",
        ],
    }
    candidate_path = output / "candidate.json"
    candidate_path.write_text(json.dumps(candidate, indent=2, allow_nan=False) + "\n")
    # Candidate is frozen before opening either held-out data source.
    evaluations = {}
    for name in [*TRAIN, VALIDATION, "step_response"]:
        data = load(directory / f"{name}.npz")
        evaluations[name] = {
            "source_sha256": hashlib.sha256(
                (directory / f"{name}.npz").read_bytes()
            ).hexdigest(),
            "conditional_2s": [
                evaluate(windows(data, axis, 2.0), model)
                for axis, model in enumerate(pooled)
            ],
            "conditional_10s": [
                evaluate(windows(data, axis, 10.0), model)
                for axis, model in enumerate(pooled)
            ],
        }
    report = {
        "candidate_sha256": hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        "evaluations": evaluations,
    }
    (output / "evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({"candidate": candidate, "evaluation": report}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.directory, args.output)
