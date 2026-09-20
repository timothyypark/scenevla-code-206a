# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Compare exact firmware-internal telemetry with the frozen physical rate fit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from drone_racer.dynamics.fit_rate_response import DT, evaluate, response


def run(directory: Path, model_path: Path, output: Path) -> dict:
    source = json.loads((directory / "report.json").read_text())
    assert source["qualified"]
    model = json.loads(model_path.read_text())
    with np.load(directory / "trace.npz") as trace:
        start, stop = trace["fdm_time_s"][[0, -1]]
    with np.load(directory / "firmware_rate_trace.npz") as trace:
        clock = trace["simulation_time_s"]
        setpoint = np.deg2rad(trace["internal_setpoint_deg_s"])
        gyro = np.deg2rad(trace["filtered_gyro_deg_s"])
    selected = (clock >= start) & (clock <= stop)
    intervals = np.diff(clock[selected])
    summaries, predictions = [], {}
    for axis, name in enumerate(["roll", "pitch", "yaw"]):
        begin = start + (stop - start) * axis / 3 + 2
        end = start + (stop - start) * (axis + 1) / 3
        grid = (
            np.arange(begin, end - 2, 2)[:, None] + np.arange(0, 2 + DT / 2, DT)[None]
        )
        data = {
            "clock": clock,
            "target": setpoint[:, axis],
            "grid": grid,
            "observed": np.interp(grid, clock, gyro[:, axis]),
        }
        summary = evaluate(data, model["pooled_axes"][axis])
        summary["axis"] = name
        summary["normalized_rmse"] = (
            summary["rmse_rad_s"] / summary["observed_std_rad_s"]
        )
        summary["interval_s"] = [begin - start, end - start]
        summary["target_window_std_range_rad_s"] = np.percentile(
            np.interp(grid, clock, setpoint[:, axis]).std(1), [0, 100]
        ).tolist()
        summaries.append(summary)
        driven, initial = response(
            data,
            model["pooled_axes"][axis]["tau_s"],
            model["pooled_axes"][axis]["delay_s"],
        )
        predictions[f"{name}_time_s"] = grid[:, 1:] - start
        predictions[f"{name}_observed_rad_s"] = data["observed"][:, 1:]
        predictions[f"{name}_predicted_rad_s"] = (
            model["pooled_axes"][axis]["gain"] * driven + initial
        )
    result = {
        "scope": "Frozen hardware internal setpoint-to-filtered gyro response versus actual SITL internal telemetry; no fit or RC arrival inference.",
        "run": str(directory),
        "motor_response": source["response"],
        "lockstep": source["transport"]["lockstep"],
        "pid_sample_interval_s_min_median_p99_max": np.percentile(
            intervals, [0, 50, 99, 100]
        ).tolist(),
        "maximum_pid_interval_error_s": float(np.abs(intervals - 0.00025).max()),
        "conditional_2s": summaries,
        "hashes": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                model_path,
                directory / "report.json",
                directory / "firmware_rate_trace.npz",
                directory / "trace.npz",
            ]
        },
        "limits": [
            "Conditional windows begin at observed gyro; this is not a free-running trajectory prediction.",
            "All complete two-second windows in each excited axis phase are retained; no error-based selection.",
            "Hardware custom RPM and sensor filtering remain absent from upstream SITL.",
            "Observed mismatch does not identify which plant or observation assumption is responsible.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(output / "predictions.npz", **predictions)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.directory, args.model, args.output), indent=2))
