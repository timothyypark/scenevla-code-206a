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
from drone_racer.interfaces.audit_sitl_configuration import header_settings, headers
from drone_racer.dynamics.fit_motor_response import (
    DT,
    load,
    make_windows,
    metrics,
    rollout,
    speed,
    steady_mask,
)


def scalar_metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    error = prediction - truth
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "p95_absolute_error": float(np.percentile(np.abs(error), 95)),
    }


def accelerometer_pt2(
    specific_force: np.ndarray, initial: np.ndarray, cutoff_hz: float
) -> np.ndarray:
    """Pinned Betaflight PT2 observation filter, integrated on the 1 ms grid.

    Both hidden stages start at the observed initial acceleration. Scores
    exclude the first 100 ms to limit that conditional-initialization effect.
    """
    correction = 1 / np.sqrt(np.sqrt(2) - 1)
    alpha = DT / (1 / (2 * correction * np.pi * cutoff_hz) + DT)
    stage1, stage2 = initial.copy(), initial.copy()
    output = np.empty_like(specific_force)
    for i in range(specific_force.shape[1]):
        stage1 += alpha * (specific_force[:, i] - stage1)
        stage2 += alpha * (stage1 - stage2)
        output[:, i] = stage2
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("signals", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = json.loads(args.model.read_text())
    assert model["reserved_flight"] == "step_response"
    assert "step_response" not in model["flights"]
    path = args.signals / "step_response.npz"
    data = load(path)
    cutoff_hz = float(header_settings(headers(args.recording))["acc_lpf_hz"])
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
    initial_acceleration = np.interp(
        window["grids"][:, 0], data["time_s"], data["acceleration_mps2"][:, 2]
    )
    scored = round(0.1 / DT)
    records: dict[str, Any] = {}
    acceleration_errors = {}
    rng = np.random.default_rng(20260920)
    for name, parameters in candidates.items():
        predicted = rollout(window, parameters)
        mse = ((predicted - observed) ** 2).mean((1, 2))
        indices = rng.integers(len(mse), size=(2000, len(mse)))
        bootstrap = np.sqrt(mse[indices].mean(1))
        predicted_force = (predicted**2).sum(-1) * 7.611e-6 / 1.625
        predicted_filtered = accelerometer_pt2(
            predicted_force, initial_acceleration, cutoff_hz
        )
        acceleration_errors[name] = (
            (predicted_filtered[:, scored:] - acceleration[:, scored:]) ** 2
        ).mean(1)
        records[name] = {
            "rotor_speed": metrics(predicted, observed),
            "window_rmse_bootstrap_95pct": np.percentile(
                bootstrap, [2.5, 97.5]
            ).tolist(),
            "worst_window_start_s": float(window["grids"][np.argmax(mse), 0]),
            "worst_window_rmse_rad_s": float(np.sqrt(mse.max())),
            "acceleration_z_mps2": scalar_metrics(predicted_force, acceleration),
            "acceleration_pt2_after_100ms_mps2": scalar_metrics(
                predicted_filtered[:, scored:], acceleration[:, scored:]
            ),
        }
    paired_indices = rng.integers(len(grid), size=(2000, len(grid)))
    acceleration_improvement = np.sqrt(
        acceleration_errors["loaded_prior"][paired_indices].mean(1)
    ) - np.sqrt(acceleration_errors["observed_candidate"][paired_indices].mean(1))
    report = {
        "schema": "aigp.motor-reserved-evaluation/2",
        "flight": "step_response",
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "signal_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "blackbox_sha256": hashlib.sha256(args.recording.read_bytes()).hexdigest(),
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "training_command_limits": command_limits,
        "static": static,
        "transient_windows": len(grid),
        "dynamic": records,
        "accelerometer_observation_model": {
            "cutoff_hz": cutoff_hz,
            "type": "Betaflight 4.4.3 PT2 with corrected cutoff",
            "integration_dt_s": DT,
            "initialization": "both stages at observed window-start accSmooth Z",
            "scoring_exclusion_s": 0.1,
            "paired_bootstrap_rmse_improvement_95pct_mps2": np.percentile(
                acceleration_improvement, [2.5, 97.5]
            ).tolist(),
            "observed_rpm_force_filtered": scalar_metrics(
                accelerometer_pt2(
                    (observed**2).sum(-1) * 7.611e-6 / 1.625,
                    initial_acceleration,
                    cutoff_hz,
                )[:, scored:],
                acceleration[:, scored:],
            ),
        },
        "qualification": {
            "rpm_response_improves_over_loaded_prior": records["observed_candidate"][
                "rotor_speed"
            ]["rmse_rad_s"]
            < records["loaded_prior"]["rotor_speed"]["rmse_rad_s"],
            "independent_acceleration_improves_over_loaded_prior": records[
                "observed_candidate"
            ]["acceleration_pt2_after_100ms_mps2"]["rmse"]
            < records["loaded_prior"]["acceleration_pt2_after_100ms_mps2"]["rmse"],
            "acceleration_improvement_resolved_by_window_bootstrap": bool(
                np.percentile(acceleration_improvement, 2.5) > 0
            ),
        },
        "limits": [
            "Confidence interval resamples windows within one flight; not a population confidence interval.",
            "accSmooth and eRPM have independent firmware filters, so neither comparison proves bare motor lag.",
            "Conditional windows initialize from observed RPM; no full-flight free-running claim.",
            "Quasi-steady scoring excludes commands >=0.98; full-throttle static extrapolation remains unqualified.",
            "The thrust coefficient and mass are prior values, not fitted to this reserved flight.",
            "The firmware observation filter is modeled; custom-firmware RPM telemetry filtering and vertical aerodynamic forces remain unresolved.",
            "The 1 ms PT2 integration follows the nominal accelerometer task period, not measured hardware task jitter.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
