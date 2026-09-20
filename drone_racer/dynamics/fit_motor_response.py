# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Fit loaded command/RPM candidates with whole-flight separation.

The dynamic fit is an observed command-to-RPM response, including telemetry
filtering. It is not automatically a pure physical motor time constant.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import least_squares, nnls

TRAIN = ("clean_lap", "flat_orbit")
VALIDATION = "slow_quick_orbit"
DT = 0.001
WINDOW = 0.25


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as arrays:
        return {key: arrays[key] for key in arrays.files}


def steady_mask(data: dict[str, np.ndarray]) -> np.ndarray:
    t = data["time_s"]
    w = data["rotor_speed_rad_s"]
    n = max(1, round(0.025 / float(np.median(np.diff(t)))))
    smoothed = uniform_filter1d(w, n, axis=0)
    rate = np.abs(np.gradient(smoothed, t, axis=0))
    return (
        (w > 250)
        & (w < 2000)
        & (data["motor_command"] > 0.08)
        & (data["motor_command"] < 0.98)
        & (data["voltage"][:, None] > 15)
        & (data["voltage"][:, None] < 26)
        & (rate < 400)
        & (t[:, None] > 0.2)
        & (t[:, None] < t[-1] - 0.2)
    )


def speed(
    command: np.ndarray, voltage: np.ndarray, coefficients: np.ndarray
) -> np.ndarray:
    """Positive root of command * voltage = a * omega + b * omega²."""
    a, b = coefficients[:, 0], coefficients[:, 1]
    drive = np.clip(command, 0, 1) * voltage
    return 2 * drive / (a + np.sqrt(a * a + 4 * b * drive))


def fit_static(datasets: list[dict[str, np.ndarray]]) -> np.ndarray:
    result = []
    for rotor in range(4):
        predictors, targets = [], []
        for data in datasets:
            keep = steady_mask(data)[:, rotor]
            w = data["rotor_speed_rad_s"][keep, rotor][::20] / 1000
            y = (data["motor_command"][keep, rotor] * data["voltage"][keep])[::20]
            assert len(w) >= 100, "insufficient quasi-steady training excitation"
            weight = 1 / np.sqrt(len(w))
            predictors.append(np.stack([w, w * w], -1) * weight)
            targets.append(y * weight)
        coefficients, _ = nnls(np.concatenate(predictors), np.concatenate(targets))
        result.append(coefficients / [1000, 1000**2])
    return np.array(result)


def metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    error = prediction - truth
    return {
        "rmse_rad_s": float(np.sqrt(np.mean(error**2))),
        "mae_rad_s": float(np.mean(np.abs(error))),
        "p95_abs_error_rad_s": float(np.percentile(np.abs(error), 95)),
        "bias_rad_s": float(error.mean()),
    }


def make_windows(
    data: dict[str, np.ndarray], coefficients: np.ndarray
) -> dict[str, np.ndarray]:
    t = data["time_s"]
    starts = np.arange(0.2, t[-1] - WINDOW - 0.2, 0.5)
    grid = starts[:, None] + np.arange(0, WINDOW + DT / 2, DT)[None]
    w = np.stack(
        [np.interp(grid, t, data["rotor_speed_rad_s"][:, r]) for r in range(4)], -1
    )
    voltage = np.interp(grid, t, data["voltage"])
    keep = (w.min((1, 2)) > 250) & (voltage.min(1) > 15)
    keep &= (w.max(1) - w.min(1)).max(1) > 80
    keep &= (
        np.linalg.norm(
            np.stack(
                [np.interp(grid, t, data["acceleration_mps2"][:, i]) for i in range(3)],
                -1,
            ),
            axis=-1,
        ).max(1)
        < 50
    )
    # Reject gaps instead of interpreting missing telemetry as plant lag.
    indices = np.searchsorted(t, grid).clip(1, len(t) - 1)
    keep &= (t[indices] - t[indices - 1]).max(1) < 0.003
    grid, w = grid[keep], w[keep]
    assert len(grid) >= 5, "insufficient powered transient windows"
    return {
        "time": t,
        "command": data["motor_command"],
        "voltage": data["voltage"],
        "grids": grid,
        "observed": w,
        "coefficients": coefficients,
    }


def rollout(windows: dict[str, np.ndarray], parameters: np.ndarray) -> np.ndarray:
    tau_up, tau_down, delay = parameters
    clock = windows["time"]
    grid = windows["grids"]
    # A held command is causal; interpolate only voltage and measured targets.
    indices = (np.searchsorted(clock, grid[:, :-1] - delay, side="right") - 1).clip(0)
    command = windows["command"][indices]
    voltage = np.interp(grid[:, :-1] - delay, clock, windows["voltage"])[..., None]
    target = speed(command, voltage, windows["coefficients"])
    state = windows["observed"][:, 0].copy()
    result = np.empty_like(windows["observed"][:, 1:])
    for index in range(target.shape[1]):
        tau = np.where(target[:, index] >= state, tau_up, tau_down)
        state += -np.expm1(-DT / tau) * (target[:, index] - state)
        result[:, index] = state
    return result


def fit_dynamic(
    windows: list[dict[str, np.ndarray]],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    def residual(parameters: np.ndarray) -> np.ndarray:
        # Equal weight per flight, no validation windows in the objective.
        return np.concatenate(
            [
                (rollout(w, parameters) - w["observed"][:, 1:]).ravel()
                / np.sqrt(w["observed"].size)
                for w in windows
            ]
        )

    trials = []
    for initial in ([0.006, 0.011, 0.0], [0.012, 0.024, 0.004], [0.030, 0.040, 0.010]):
        fit = least_squares(
            residual,
            initial,
            bounds=([0.001, 0.001, 0.0], [0.15, 0.15, 0.025]),
            diff_step=0.02,
            max_nfev=50,
            x_scale=[0.01, 0.01, 0.005],
        )
        trials.append(
            {
                "initial": initial,
                "parameters": fit.x.tolist(),
                "cost": float(fit.cost),
                "evaluations": fit.nfev,
                "converged": bool(fit.success),
            }
        )
        print(f"dynamic trial {trials[-1]}", flush=True)
    best = min(trials, key=lambda entry: entry["cost"])
    return np.array(best["parameters"]), trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("signals", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = (*TRAIN, VALIDATION)
    datasets = {name: load(args.signals / f"{name}.npz") for name in names}
    coefficients = fit_static([datasets[name] for name in TRAIN])
    windows = {
        name: make_windows(data, coefficients) for name, data in datasets.items()
    }
    parameters, trials = fit_dynamic([windows[name] for name in TRAIN])
    reports = {}
    for name, data in datasets.items():
        keep = steady_mask(data)
        nominal = np.sqrt(3.6 * 1.625 * 9.80665 / (4 * 7.611e-6))
        predicted = speed(data["motor_command"], data["voltage"][:, None], coefficients)
        baseline = nominal * np.sqrt(np.clip(data["motor_command"], 0, 1))
        reports[name] = {
            "role": "train" if name in TRAIN else "validation",
            "source_sha256": hashlib.sha256(
                (args.signals / f"{name}.npz").read_bytes()
            ).hexdigest(),
            "quasi_steady_samples": int(keep.sum()),
            "command_range_selected": [
                float(data["motor_command"][keep].min()),
                float(data["motor_command"][keep].max()),
            ],
            "voltage_range": [
                float(data["voltage"].min()),
                float(data["voltage"].max()),
            ],
            "static_candidate": metrics(
                predicted[keep], data["rotor_speed_rad_s"][keep]
            ),
            "static_sqrt_baseline": metrics(
                baseline[keep], data["rotor_speed_rad_s"][keep]
            ),
            "transient_windows": len(windows[name]["grids"]),
            "dynamic_candidate": metrics(
                rollout(windows[name], parameters), windows[name]["observed"][:, 1:]
            ),
            "loaded_prior": metrics(
                rollout(windows[name], np.array([0.006, 0.011, 0])),
                windows[name]["observed"][:, 1:],
            ),
            "props_off_prior": metrics(
                rollout(windows[name], np.array([0.1322581768, 0.1359841824, 0])),
                windows[name]["observed"][:, 1:],
            ),
        }
        print(name, json.dumps(reports[name]), flush=True)
    result = {
        "schema": "aigp.loaded-motor-candidate/1",
        "train_flights": list(TRAIN),
        "validation_flight": VALIDATION,
        "reserved_flight": "step_response",
        "motor_order": ["RR", "FR", "RL", "FL"],
        "static_equation": "command * voltage = a * omega + b * omega^2",
        "coefficients_a_b": coefficients.tolist(),
        "tau_up_s": float(parameters[0]),
        "tau_down_s": float(parameters[1]),
        "observed_delay_s": float(parameters[2]),
        "trials": trials,
        "flights": reports,
        "limitations": [
            "Conditional 0.25 s motor rollouts initialized from measured RPM",
            "Timing includes blackbox and RPM telemetry filters; pure motor lag is not established",
            "Command map is qualified only within recorded excitation/voltage ranges",
            "No step_response data were read by this fitting command",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
