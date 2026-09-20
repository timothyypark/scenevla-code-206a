# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Evaluate the frozen motor candidate on the reserved step-response flight.

No parameters are fitted here. Report interpolation and extrapolation separately,
plus an independent accelerometer comparison with the pre-existing thrust prior.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from fit_motor_response import load, make_windows, metrics, rollout, speed, steady_mask


def scalar_metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    error = prediction - truth
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "p95_absolute_error": float(np.percentile(np.abs(error), 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("signals", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = json.loads(args.model.read_text())
    assert model["reserved_flight"] == "step_response"
    assert "step_response" not in model["flights"]
    path = args.signals / "step_response.npz"
    data = load(path)
    coefficients = np.asarray(model["coefficients_a_b"])
    window = make_windows(data, coefficients)
    candidates = {
        "observed_candidate": np.array(
            [model["tau_up_s"], model["tau_down_s"], model["observed_delay_s"]]
        ),
        "loaded_prior": np.array([0.006, 0.011, 0]),
        "props_off_prior": np.array([0.1322581768, 0.1359841824, 0]),
    }
    command_limits = [
        min(
            model["flights"][n]["command_range_selected"][0]
            for n in model["train_flights"]
        ),
        max(
            model["flights"][n]["command_range_selected"][1]
            for n in model["train_flights"]
        ),
    ]
    keep = steady_mask(data)
    interpolating = (data["motor_command"] >= command_limits[0]) & (
        data["motor_command"] <= command_limits[1]
    )
    prediction = speed(data["motor_command"], data["voltage"][:, None], coefficients)
    static = {}
    for name, mask in [
        ("all_selected", keep),
        ("within_training_command", keep & interpolating),
        ("outside_training_command", keep & ~interpolating),
    ]:
        if mask.any():
            static[name] = {
                "samples": int(mask.sum()),
                **metrics(prediction[mask], data["rotor_speed_rad_s"][mask]),
            }
    grid = window["grids"][:, 1:]
    observed = window["observed"][:, 1:]
    acceleration = np.interp(grid, data["time_s"], data["acceleration_mps2"][:, 2])
    records: dict[str, Any] = {}
    rng = np.random.default_rng(20260920)
    for name, parameters in candidates.items():
        predicted = rollout(window, parameters)
        mse = ((predicted - observed) ** 2).mean((1, 2))
        indices = rng.integers(len(mse), size=(2000, len(mse)))
        bootstrap = np.sqrt(mse[indices].mean(1))
        predicted_force = (predicted**2).sum(-1) * 7.611e-6 / 1.625
        records[name] = {
            "rotor_speed": metrics(predicted, observed),
            "window_rmse_bootstrap_95pct": np.percentile(
                bootstrap, [2.5, 97.5]
            ).tolist(),
            "worst_window_start_s": float(window["grids"][np.argmax(mse), 0]),
            "worst_window_rmse_rad_s": float(np.sqrt(mse.max())),
            "acceleration_z_mps2": scalar_metrics(predicted_force, acceleration),
        }
    report = {
        "schema": "aigp.motor-reserved-evaluation/1",
        "flight": "step_response",
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "signal_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "training_command_limits": command_limits,
        "static": static,
        "transient_windows": len(grid),
        "dynamic": records,
        "qualification": {
            "rpm_response_improves_over_loaded_prior": records["observed_candidate"][
                "rotor_speed"
            ]["rmse_rad_s"]
            < records["loaded_prior"]["rotor_speed"]["rmse_rad_s"],
            "independent_acceleration_improves_over_loaded_prior": records[
                "observed_candidate"
            ]["acceleration_z_mps2"]["rmse"]
            < records["loaded_prior"]["acceleration_z_mps2"]["rmse"],
        },
        "limits": [
            "Confidence interval resamples windows within one flight; not a population confidence interval.",
            "accSmooth and eRPM have independent firmware filters, so neither comparison proves bare motor lag.",
            "Conditional windows initialize from observed RPM; no full-flight free-running claim.",
            "Quasi-steady scoring excludes commands >=0.98; full-throttle static extrapolation remains unqualified.",
            "The thrust coefficient and mass are prior values, not fitted to this reserved flight.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
