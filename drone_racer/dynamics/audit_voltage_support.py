# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Measure recording coverage of the frozen 22–25 V training randomization."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from drone_racer.dynamics.fit_motor_response import steady_mask


def summarize(values: np.ndarray) -> dict:
    return {
        "samples": len(values),
        "voltage_percentiles_0_1_5_50_95_99_100": np.percentile(
            values, [0, 1, 5, 50, 95, 99, 100]
        ).tolist(),
        "fraction_below_22_v": float(np.mean(values < 22)),
        "fraction_above_25_v": float(np.mean(values > 25)),
        "fraction_outside_22_to_25_v": float(np.mean((values < 22) | (values > 25))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", type=Path, required=True)
    parser.add_argument("--motor-candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    candidate = json.loads(args.motor_candidate.read_text())
    flights = {}
    for name in ["clean_lap", "flat_orbit", "slow_quick_orbit", "step_response"]:
        path = args.signals / f"{name}.npz"
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if name in candidate["flights"]:
            assert digest == candidate["flights"][name]["source_sha256"]
        powered = (
            (data["rotor_speed_rad_s"].min(1) > 250)
            & (np.linalg.norm(data["acceleration_mps2"], axis=1) < 50)
            & (data["voltage"] > 15)
        )
        steady = steady_mask(data)
        # Steady-mask samples are rotor weighted, matching the static fit's cohort.
        repeated_voltage = np.broadcast_to(data["voltage"][:, None], steady.shape)
        flights[name] = {
            "source_sha256": digest,
            "powered_low_impact": summarize(data["voltage"][powered]),
            "static_fit_eligible_rotor_samples": summarize(repeated_voltage[steady]),
        }
    report = {
        "audited_utc": datetime.now(timezone.utc).isoformat(),
        "training_randomization_v": [22, 25],
        "motor_candidate_sha256": hashlib.sha256(
            args.motor_candidate.read_bytes()
        ).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "flights": flights,
        "limits": [
            "Voltage is filtered firmware telemetry. The powered/acceleration screen is not ground-truth airborne classification.",
            "These are descriptive sample fractions, not independent flight-level confidence intervals or probability-distribution estimates.",
            "The original static-fit quality gate is retained; powered screening additionally excludes large measured accelerations but retains low-voltage tails.",
            "Source E28 independently reports bag hover at 20.8 V, outside this frozen DR range, and a 7% lower thrust-to-mass ratio with battery mass unresolved.",
            "Neither training bounds nor fitted parameters are changed after viewing reserved recordings. Coverage does not establish robustness inside or outside a range.",
        ],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
