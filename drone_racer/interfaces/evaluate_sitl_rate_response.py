# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Compare the frozen physical rate model plus recorded RC smoothing with SITL.

MSP send/ack times bracket arrival. Use simulation time inferred from the
recorded physics clock, not wall time, when the simulator runs slowly.
No hardware parameter is fitted by this evaluator.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.signal import lfilter


def evaluate(run: Path, model_path: Path, output: Path) -> dict:
    report = json.loads((run / "report.json").read_text())
    assert report["qualified"], "only compare completed, qualified flight experiments"
    profile_path = next(
        Path(p) for p in report["hashes"] if Path(p).name == "aigp_drone691460.bf.txt"
    )
    assert (
        hashlib.sha256(profile_path.read_bytes()).hexdigest()
        == report["hashes"][str(profile_path)]
    )
    settings = dict(
        re.findall(r"^set ([a-z0-9_]+) = (.+)$", profile_path.read_text(), re.MULTILINE)
    )
    assert all(settings[f"{axis}_expo"] == "0" for axis in ["roll", "pitch", "yaw"])
    cutoff = float(settings["rc_smoothing_setpoint_cutoff"])
    assert cutoff > 0, "automatic RC cutoff needs an actual measured cutoff trace"
    model = json.loads(model_path.read_text())
    with np.load(run / "trace.npz") as data:
        clock, wall = data["t"], data["wall_t"]
        observed = data["rate"]
    with np.load(run / "rc_trace.npz") as data:
        sent, ack, rc = data["sent_wall_t"], data["ack_wall_t"], data["channels"]
    dt = 0.00025
    grid = np.arange(0, clock[-1], dt)
    truth = np.stack(
        [
            np.interp(grid, clock + report["transport"]["physics_dt_s"], observed[:, i])
            for i in range(3)
        ],
        -1,
    )
    sticks = (rc[:, [0, 1, 3]] - 1500) / 500
    sticks[:, 2] *= -1
    rc_rates = np.array(
        [float(settings[f"{axis}_rc_rate"]) / 100 for axis in ["roll", "pitch", "yaw"]]
    )
    super_rates = np.array(
        [float(settings[f"{axis}_srate"]) / 100 for axis in ["roll", "pitch", "yaw"]]
    )
    assert (rc_rates <= 2).all(), "high-rate Betaflight scaling is outside this profile"
    raw_rates = np.deg2rad(200 * rc_rates) * sticks / (1 - super_rates * np.abs(sticks))
    correction = 1 / np.sqrt(2 ** (1 / 3) - 1)
    alpha = dt / (1 / (2 * np.pi * correction * cutoff) + dt)
    pole = 1 - alpha
    summaries = {}
    predictions = {}
    for endpoint, event_wall in [("send", sent), ("ack", ack)]:
        event_sim = np.interp(event_wall, wall, clock)
        index = (
            np.searchsorted(event_sim, grid, side="right").clip(1, len(event_sim)) - 1
        )
        target = raw_rates[index]
        filtered = lfilter(
            [alpha**3], [1, -3 * pole, 3 * pole**2, -(pole**3)], target, axis=0
        )
        prediction = np.empty_like(filtered)
        axes = []
        for axis, parameters in enumerate(model["pooled_axes"]):
            delayed = np.interp(grid - parameters["delay_s"], grid, filtered[:, axis])
            rate_pole = np.exp(-dt / parameters["tau_s"])
            prediction[:, axis] = lfilter(
                [0, (1 - rate_pole) * parameters["gain"]], [1, -rate_pole], delayed
            )
            start, stop = clock[-1] * axis / 3 + 2, clock[-1] * (axis + 1) / 3
            selected = (grid >= start) & (grid < stop)
            error = prediction[selected, axis] - truth[selected, axis]
            rms = float(np.sqrt(np.mean(error**2)))
            signal_std = float(truth[selected, axis].std())
            axes.append(
                {
                    "axis": ["roll", "pitch", "yaw"][axis],
                    "interval_s": [start, stop],
                    "rmse_rad_s": rms,
                    "observed_std_rad_s": signal_std,
                    "normalized_rmse": rms / signal_std,
                    "bias_rad_s": float(error.mean()),
                    "p95_abs_error_rad_s": float(np.percentile(np.abs(error), 95)),
                }
            )
        summaries[endpoint] = axes
        predictions[endpoint] = prediction[::8]
    result = {
        "scope": "frozen hardware internal-rate response plus 15 Hz firmware PT3, evaluated against ideal-state SITL gyro",
        "run": str(run),
        "physics_dt_s": report["transport"]["physics_dt_s"],
        "firmware_dt_s": dt,
        "setpoint_cutoff_hz": cutoff,
        "motor_response": report["response"],
        "input_hashes": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                model_path,
                run / "report.json",
                run / "trace.npz",
                run / "rc_trace.npz",
                Path(__file__),
            ]
        },
        "arrival_brackets": summaries,
        "limits": [
            "MSP send and reply bracket receipt but do not reveal its exact firmware processing timestamp.",
            "SITL ideal gyro lacks custom hardware RPM filtering, vibration, and gyro sensor filtering.",
            "No parameter is retuned on these experiments; discrepancies remain model limitations.",
            "Full rotational saturation and collective dynamics require separate force/torque evaluation.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        output / "response.npz", time_s=grid[::8], observed=truth[::8], **predictions
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.run, args.model, args.output), indent=2))
