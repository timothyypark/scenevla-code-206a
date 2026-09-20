# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Stream every archived SITL sample and independently recompute tracking metrics."""

import argparse
import hashlib
import json
import math
import zipfile
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def chunks(
    archive: zipfile.ZipFile, name: str, rows: int = 65536
) -> Iterator[np.ndarray]:
    with archive.open(f"{name}.npy") as stream:
        version = np.lib.format.read_magic(stream)
        assert version in [(1, 0), (2, 0)]
        read_header = (
            np.lib.format.read_array_header_1_0
            if version == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        shape, fortran, dtype = read_header(stream)
        assert not fortran and not dtype.hasobject and len(shape) >= 1
        width = math.prod(shape[1:])
        for start in range(0, shape[0], rows):
            count = min(rows, shape[0] - start)
            raw = stream.read(count * width * dtype.itemsize)
            assert len(raw) == count * width * dtype.itemsize
            yield np.frombuffer(raw, dtype=dtype).reshape(count, *shape[1:])
        assert stream.read(1) == b""  # Also completes ZIP CRC verification.


def array_audit(archive: zipfile.ZipFile, name: str, dt: float) -> dict:
    count, minimum, maximum, gap_error, previous = 0, np.inf, -np.inf, 0.0, None
    first = None
    digest = hashlib.sha256()
    width = 0
    for values in chunks(archive, name):
        assert np.isfinite(values).all(), name
        width = math.prod(values.shape[1:])
        count += len(values)
        minimum = min(minimum, float(values.min()))
        maximum = max(maximum, float(values.max()))
        digest.update(values.tobytes())
        if name in ["t", "fdm_time_s", "wall_t", "simulation_time_s"]:
            assert values.ndim == 1
            if first is None:
                first = float(values[0])
            difference = np.diff(values)
            if previous is not None:
                difference = np.append(values[0] - previous, difference)
            assert np.all(difference > 0), name
            if name != "wall_t":
                gap_error = max(gap_error, float(np.max(np.abs(difference - dt))))
            previous = float(values[-1])
    result = {
        "rows": count,
        "values_per_row": width,
        "min": minimum,
        "max": maximum,
        "data_sha256": digest.hexdigest(),
    }
    if first is not None:
        result.update(first=first, last=previous)
        if name != "wall_t":
            result["maximum_interval_error_s"] = gap_error
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report_path = args.run / "report.json"
    report = json.loads(report_path.read_text())
    dt = report["transport"]["physics_dt_s"]
    duration = report["acceptance"]["requested_duration_s"]
    with zipfile.ZipFile(args.run / "trace.npz") as archive:
        names = [Path(name).stem for name in archive.namelist()]
        assert set(names) == {
            "t",
            "fdm_time_s",
            "wall_t",
            "position",
            "velocity",
            "rate",
            "requested_rate",
            "target",
            "tilt_rad",
            "pwm",
            "rc",
            "rotor_speed",
        }
        arrays = {}
        for name in names:
            arrays[name] = array_audit(archive, name, dt)
            assert arrays[name]["rows"] == report["metrics"]["samples"]
            print(name, arrays[name]["rows"], flush=True)
        squared = np.zeros(3)
        settled_squared, settled_values, maximum_error = 0.0, 0, 0.0
        for clock, position, target in zip(
            chunks(archive, "t"),
            chunks(archive, "position"),
            chunks(archive, "target"),
            strict=True,
        ):
            error = position - target
            squared += np.sum(error**2, axis=0)
            maximum_error = max(
                maximum_error, float(np.linalg.norm(error, axis=1).max())
            )
            keep = np.ones(len(clock), dtype=bool)
            for event in [0, duration / 3, duration / 2, 2 * duration / 3]:
                keep &= (clock < event) | (clock >= event + 5)
            settled_squared += float(np.sum(error[keep] ** 2))
            settled_values += error[keep].size
    metrics = {
        "position_rmse_m": np.sqrt(squared / arrays["t"]["rows"]).tolist(),
        "settled_position_rmse_m": math.sqrt(settled_squared / settled_values),
        "max_position_error_m": maximum_error,
        "max_tilt_deg": math.degrees(arrays["tilt_rad"]["max"]),
    }
    for key, value in metrics.items():
        assert np.allclose(value, report["metrics"][key], atol=1e-10, rtol=1e-8), key
    assert arrays["t"]["maximum_interval_error_s"] < 1e-9
    assert arrays["fdm_time_s"]["maximum_interval_error_s"] < 1e-9
    assert abs(arrays["t"]["last"] - report["metrics"]["simulated_s"]) < 1e-9
    telemetry = {}
    telemetry_path = args.run / "firmware_rate_trace.npz"
    if telemetry_path.exists():
        with zipfile.ZipFile(telemetry_path) as archive:
            for member in archive.namelist():
                name = Path(member).stem
                telemetry[name] = array_audit(archive, name, 2 * dt)
                assert (
                    telemetry[name]["rows"] == report["firmware_rate_telemetry_samples"]
                )
        assert telemetry["simulation_time_s"]["maximum_interval_error_s"] < 1e-9
    result = {
        "audited_utc": datetime.now(timezone.utc).isoformat(),
        "run": str(args.run.resolve()),
        "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "flight_arrays": arrays,
        "firmware_arrays": telemetry,
        "recomputed_metrics": metrics,
        "scope": "Every float in all archived flight and optional internal-rate arrays checked for finiteness; ZIP CRC verified by reading complete members; clock spacing and tracking metrics independently recomputed in bounded memory.",
        "qualified_flight_report": report["qualified"],
    }
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
