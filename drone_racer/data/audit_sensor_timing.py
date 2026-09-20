# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Measure joint sensor availability at policy ticks without fitting independent delays.

MCAP log time is recorder availability, not detector or estimator completion.
The calibrated camera offset is applied explicitly and reported separately.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

TOPICS = ("/arducam/image_raw/compressed", "/imu/data_raw")
SPLITS = {
    "flight_20260917_204052": "train",
    "flight_20260920_004257": "train",
    "flight_20260918_224118": "validation_stress",
    "flight_20260920_010049": "reserved",
}
CAMERA_OFFSET_S = -0.014807525633990449


def distribution(values: np.ndarray) -> dict[str, float]:
    return dict(
        zip(
            ("min", "p50", "p95", "p99", "max"),
            map(float, np.percentile(values, [0, 50, 95, 99, 100])),
            strict=True,
        )
    )


def latest_age(
    grid: np.ndarray, arrival: np.ndarray, observation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    assert np.all(np.diff(arrival) >= 0), "arrival clock went backwards"
    assert len(arrival) == len(observation) and len(arrival) > 1
    indices = np.searchsorted(arrival, grid, side="right") - 1
    valid = indices >= 0
    age = np.full(len(grid), np.nan)
    age[valid] = grid[valid] - observation[indices[valid]]
    return age, indices


def long_runs(mask: np.ndarray, dt: float) -> dict[str, float | int]:
    edges = np.diff(np.r_[False, mask, False].astype(int))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return {
        "events": len(lengths),
        "longest_s": float(np.max(lengths) * dt) if len(lengths) else 0.0,
        "fraction": float(mask.mean()),
    }


def audit(
    directory: Path,
    output: Path,
    policy_dt: float,
    roles: tuple[str, ...] = ("train", "validation_stress", "reserved"),
) -> dict[str, Any]:
    assert policy_dt > 0
    output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for name, role in SPLITS.items():
        if role not in roles:
            continue
        source = directory / (name + ".json")
        report = json.loads(source.read_text())
        assert report["complete"] and not report["decode_errors"], (
            f"{name}: quarantined recording"
        )
        clocks = []
        with np.load(directory / (name + ".npz")) as arrays:
            for topic in TOPICS:
                key = report["topics"][topic]["array_key"]
                clock = arrays[key + "_timestamps_ns"]
                assert (clock[:, 2] > 0).all(), (
                    f"{name} {topic}: missing capture stamps"
                )
                clocks.append(clock)
        origin = min(c[0, 0] for c in clocks)
        series = [((c[:, 0] - origin) / 1e9, (c[:, 2] - origin) / 1e9) for c in clocks]
        start = max(s[0][0] for s in series)
        end = min(s[0][-1] for s in series)
        assert end - start > 30
        grid = np.arange(start, end, policy_dt)
        corrected, raw, channel_reports = [], [], {}
        indices = []
        for topic, (arrival, observation), offset in zip(
            TOPICS, series, [CAMERA_OFFSET_S, 0.0], strict=True
        ):
            uncorrected, selected = latest_age(grid, arrival, observation)
            age = uncorrected - offset
            assert np.isfinite(age).all()
            corrected.append(age)
            raw.append(uncorrected)
            indices.append(selected)
            channel_reports[topic] = {
                "messages": len(arrival),
                "header_nonincreasing": int((np.diff(observation) <= 0).sum()),
                "source_interval_ms": distribution(np.diff(observation) * 1000),
                "record_arrival_interval_ms": distribution(np.diff(arrival) * 1000),
                "record_age_ms": distribution((arrival - observation) * 1000),
                "policy_age_raw_ms": distribution(uncorrected * 1000),
                "policy_age_corrected_ms": distribution(age * 1000),
                "future_observation_count": int((age < 0).sum()),
                "stale_over_100ms": long_runs(age > 0.1, policy_dt),
                "stale_over_500ms": long_runs(age > 0.5, policy_dt),
                "maximum_repeated_policy_ticks": long_runs(
                    np.r_[False, np.diff(selected) == 0], policy_dt
                ),
            }
        joint = np.stack(corrected, -1)
        np.savez_compressed(
            output / (name + ".npz"),
            policy_time_s=grid,
            age_s=joint,
            raw_age_s=np.stack(raw, -1),
            source_indices=np.stack(indices, -1),
        )
        reports[name] = {
            "role": role,
            "mcap_sha256": report["sha256"],
            "audit_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "joint_duration_s": float(end - start),
            "policy_ticks": len(grid),
            "channels": channel_reports,
            "joint_age_correlation": float(np.corrcoef(joint.T)[0, 1]),
            "both_stale_over_100ms": long_runs((joint > 0.1).all(1), policy_dt),
        }
    result = {
        "schema": "aigp.joint-sensor-timing/1",
        "policy_dt_s": policy_dt,
        "camera_offset_s": CAMERA_OFFSET_S,
        "topic_order": list(TOPICS),
        "flights": reports,
        "limits": [
            "Recorder availability does not include detector, VIO, policy or transport execution time.",
            "Camera offset comes from the 2026-09-20 remounted-camera calibration; application to earlier flights is an explicit timing assumption.",
            "Replay contiguous paired camera/IMU windows; independent Gaussian draws erase bursts and temporal correlation.",
            "No VIO or detector position-error distribution is identified by these clock measurements.",
            "All complete selected recordings are retained, including the slow-camera validation stress recording.",
        ],
    }
    (output / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    manifest = {
        "scope": result["limits"][0],
        "policy_dt_s": policy_dt,
        "files": {
            name + ".npz": {
                "role": report["role"],
                "mcap_sha256": report["mcap_sha256"],
                "audit_sha256": report["audit_sha256"],
                "sha256": hashlib.sha256(
                    (output / (name + ".npz")).read_bytes()
                ).hexdigest(),
                "samples": report["policy_ticks"],
            }
            for name, report in reports.items()
        },
    }
    (output / "SOURCE.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy-dt", type=float, default=0.02)
    parser.add_argument(
        "--roles",
        nargs="+",
        choices=sorted(set(SPLITS.values())),
        default=sorted(set(SPLITS.values())),
    )
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.audit_directory, args.output, args.policy_dt, tuple(args.roles)),
            indent=2,
        )
    )
