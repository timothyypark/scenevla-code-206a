# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Check frozen rigid-body/rotor priors against recorded angular momentum.

No parameters, offsets, delays or filters are fitted. Recorded motor speeds
isolate torque/momentum consistency from command-to-RPM response assumptions.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

INERTIA = np.array([0.00829, 0.00966, 0.01793])
SIGNS = np.array([1.0, -1.0, 1.0, -1.0])
KF = 7.611e-6
JR = 2.4e-5
CTAU = 0.015


def observed_windows(
    data: dict[str, np.ndarray], dt: float = 0.001
) -> dict[str, np.ndarray]:
    clock = data["time_s"]
    grid = np.arange(0.2, clock[-1] - 0.3 - 0.2, 0.3)[:, None]
    grid = grid + np.arange(round(0.3 / dt) + 1)[None] * dt
    indices = (np.searchsorted(clock, grid, side="right") - 1).clip(0, len(clock) - 2)
    rotor = np.stack(
        [np.interp(grid, clock, data["rotor_speed_rad_s"][:, i]) for i in [3, 1, 0, 2]],
        -1,
    )
    # E13 explicitly verifies that the hardware blackbox gyro is already FLU.
    rate = np.stack(
        [np.interp(grid, clock, data["gyro_rad_s"][:, i]) for i in range(3)], -1
    )
    acceleration = np.stack(
        [np.interp(grid, clock, data["acceleration_mps2"][:, i]) for i in range(3)], -1
    )
    powered = (rotor.min((1, 2)) > 250) & (
        np.interp(grid, clock, data["voltage"]).min(1) > 15
    )
    contiguous = (clock[indices + 1] - clock[indices]).max(1) < 0.003
    impact_free = np.linalg.norm(acceleration, axis=-1).max(1) < 50
    keep = powered & contiguous & impact_free
    return {
        "time": grid[keep],
        "rotor": rotor[keep],
        "rate": rate[keep],
        "total_windows": np.array(len(grid)),
        "kept_windows": np.array(np.sum(keep)),
    }


def momentum_prediction(
    windows: dict[str, np.ndarray], yaw_drag: float, rotor_inertia: float
) -> np.ndarray:
    clock, rotor, rate = (windows[k] for k in ["time", "rotor", "rate"])
    forces = KF * rotor**2
    torque = np.stack(
        [
            (forces[..., 0] - forces[..., 1] - forces[..., 2] + forces[..., 3])
            * 0.1413
            * 0.5,
            -(forces[..., 0] + forces[..., 1] - forces[..., 2] - forces[..., 3])
            * 0.1095,
            CTAU * (forces @ SIGNS),
        ],
        -1,
    )
    spin = rotor @ SIGNS
    momentum = INERTIA * rate
    momentum[..., 2] -= rotor_inertia * spin
    external = torque - np.cross(rate, momentum)
    external[..., 2] -= yaw_drag * INERTIA[2] * rate[..., 2]
    impulse = trapezoid(external, x=clock[..., None], axis=1)
    impulse[:, 2] += rotor_inertia * (spin[:, -1] - spin[:, 0])
    return impulse / INERTIA


def summarize(prediction: np.ndarray, truth: np.ndarray, selected: np.ndarray) -> dict:
    if not np.any(selected):
        return {"windows": 0}
    prediction, truth = prediction[selected], truth[selected]
    error = prediction - truth
    variance = float(np.var(truth))
    return {
        "windows": len(truth),
        "observed_rate_change_std_rad_s": float(np.sqrt(variance)),
        "rate_change_rmse_rad_s": float(np.sqrt(np.mean(error**2))),
        "rate_change_bias_rad_s": float(np.mean(error)),
        "rate_change_mae_rad_s": float(np.mean(np.abs(error))),
        "p95_abs_rate_change_error_rad_s": float(np.percentile(np.abs(error), 95)),
        "r_squared": float(1 - np.mean(error**2) / variance) if variance else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    models = {
        "native_baseline": (0.0, JR),
        "source_yaw_prior": (0.38, JR),
        "without_rotor_inertia": (0.38, 0.0),
    }
    declared = {
        "declared_utc": datetime.now(timezone.utc).isoformat(),
        "models_yaw_drag_per_s_and_rotor_inertia": models,
        "inertia_kg_m2": INERTIA.tolist(),
        "thrust_coefficient": KF,
        "reaction_arm_m": CTAU,
        "roll_arm_times_effectiveness_m": 0.1413 * 0.5,
        "pitch_arm_times_effectiveness_m": 0.1095,
        "window_s": 0.3,
        "primary": "All contiguous powered windows with measured acceleration norm below50m/s2; no error-based selection.",
        "secondary": "Per-axis measured gyro peak-to-peak >0.2rad/s in the same windows.",
        "integration_dt_s": [0.001, 0.0005],
        "shared_cohort": "Quality gates are applied once on the finer0.5ms grid;1ms integration uses every second sample of those same windows.",
        "conventions": "Hardware gyro is already FLU per E13. Blackbox RR/FR/RL/FL motors reorder3/1/0/2 to FL/FR/RR/RL. Reaction signs+/-/+/-.",
        "evidence_sha256": hashlib.sha256(args.evidence.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (args.output / "declaration.json").write_text(json.dumps(declared, indent=2) + "\n")
    flights = {}
    for name in ["clean_lap", "flat_orbit", "slow_quick_orbit", "step_response"]:
        path = args.signals / f"{name}.npz"
        with np.load(path) as archive:
            data = {key: archive[key] for key in archive.files}
        fine = observed_windows(data, 0.0005)
        coarse = {
            **fine,
            **{key: fine[key][:, ::2] for key in ["time", "rotor", "rate"]},
        }
        truth = coarse["rate"][:, -1] - coarse["rate"][:, 0]
        excited = np.ptp(coarse["rate"], axis=1) > 0.2
        report = {
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "total_windows": int(coarse["total_windows"]),
            "kept_windows": int(coarse["kept_windows"]),
            "models": {},
        }
        arrays = {
            "window_start_s": coarse["time"][:, 0],
            "observed_rate_change_rad_s": truth,
            "excited": excited,
        }
        for model, (drag, inertia) in models.items():
            predicted = momentum_prediction(coarse, drag, inertia)
            refined = momentum_prediction(fine, drag, inertia)
            report["models"][model] = {
                "all_powered": [
                    summarize(
                        predicted[:, i], truth[:, i], np.ones(len(truth), dtype=bool)
                    )
                    for i in range(3)
                ],
                "excited": [
                    summarize(predicted[:, i], truth[:, i], excited[:, i])
                    for i in range(3)
                ],
                "integration_refinement_rms_rad_s": np.sqrt(
                    np.mean((predicted - refined) ** 2, axis=0)
                ).tolist(),
            }
            arrays[f"{model}_predicted_rate_change_rad_s"] = predicted
        np.savez_compressed(args.output / f"{name}.npz", allow_pickle=False, **arrays)
        flights[name] = report
    result = {
        "scope": "Fixed-prior conditional0.3s angular-momentum check against recorded gyro and motor speed, not a fitted model or free-running flight prediction.",
        "declaration": declared,
        "flights": flights,
        "limits": [
            "No gyro/RPM timing or filtering correction is fitted; telemetry errors can contribute to the residual.",
            "The source evidence already discusses these flights, so this is not proof on wholly unseen hardware data.",
            "The acceleration screen excludes large impacts but cannot identify all contact without ground truth.",
            "Shared thrust coefficient, roll effectiveness, pitch effectiveness and COM alignment remain model assumptions.",
            "All priors and actor-training sources remain unchanged regardless of these results.",
        ],
    }
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
