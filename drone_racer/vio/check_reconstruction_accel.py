"""Check metric visual displacement against recorded specific force.

Triangular acceleration integrals predict changes in interval-average velocity.
Constant velocity cancels; no differentiated or smoothed position labels are used.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml
from scipy.integrate import trapezoid
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


def windows(
    times: np.ndarray,
    positions: np.ndarray,
    rotations: np.ndarray,
    stamps: np.ndarray,
    acceleration: np.ndarray,
    camera_imu: np.ndarray,
    lever: np.ndarray,
    offset: float,
) -> dict:
    selected = [0]
    for index in range(1, len(times)):
        if times[index] - times[selected[-1]] >= 0.45:
            selected.append(index)
    interpolation = Slerp(times, Rotation.from_matrix(rotations))
    records = []
    for first, center, last in zip(selected, selected[1:], selected[2:]):
        t0, t1, t2 = times[[first, center, last]]
        left, right = t1 - t0, t2 - t1
        if (
            max(left, right) > 0.75
            or t0 + offset < stamps[0]
            or t2 + offset > stamps[-1]
        ):
            continue
        grid = np.unique(
            np.r_[
                np.linspace(t0, t1, int(np.ceil(left / 0.01)) + 1),
                np.linspace(t1, t2, int(np.ceil(right / 0.01)) + 1),
            ]
        )
        weight = np.minimum((grid - t0) / left, (t2 - grid) / right)
        world_imu = interpolation(grid).as_matrix() @ camera_imu
        measured = np.stack(
            [np.interp(grid + offset, stamps, axis) for axis in acceleration.T], axis=-1
        )
        world_force = np.einsum("nij,nj->ni", world_imu, measured)
        integral = trapezoid(weight[:, None] * world_force, grid, axis=0)
        bias_matrix = trapezoid(weight[:, None, None] * world_imu, grid, axis=0)
        visual = (positions[last] - positions[center]) / right - (
            positions[center] - positions[first]
        ) / left
        shifts = rotations[[first, center, last]] @ lever
        lever_change = (shifts[2] - shifts[1]) / right - (shifts[1] - shifts[0]) / left
        gravity = np.array([0, 0, -9.80665]) * (left + right) / 2
        records.append((t1, visual, integral + gravity - lever_change, bias_matrix))
    assert len(records) >= 20, "Insufficient contiguous camera/IMU windows"
    return {
        "times": np.array([row[0] for row in records]),
        "visual": np.array([row[1] for row in records]),
        "target": np.array([row[2] for row in records]),
        "bias_matrix": np.array([row[3] for row in records]),
    }


def compare(data: dict) -> dict:
    fitting = np.floor(data["times"] / 5).astype(int) % 2 == 0
    assert fitting.sum() >= 10 and (~fitting).sum() >= 10
    visual, target, matrix = data["visual"], data["target"], data["bias_matrix"]

    def residual(values: np.ndarray) -> np.ndarray:
        return values[0] * visual + matrix @ values[1:4] - target

    fixed = least_squares(
        lambda bias: residual(np.r_[1, bias])[fitting].ravel(),
        np.zeros(3),
        loss="soft_l1",
        f_scale=0.1,
        max_nfev=100,
    )
    free = least_squares(
        lambda values: residual(values)[fitting].ravel(),
        np.r_[1, np.zeros(3)],
        bounds=([0.1, -np.inf, -np.inf, -np.inf], [3, np.inf, np.inf, np.inf]),
        loss="soft_l1",
        f_scale=0.1,
        max_nfev=100,
    )
    result = {}
    for name, values in [
        ("gate_scale_zero_bias", np.r_[1, np.zeros(3)]),
        ("gate_scale_fit_bias", np.r_[1, fixed.x]),
        ("fit_scale_and_bias", free.x),
    ]:
        errors = residual(values)
        metrics = {}
        for role, mask in [
            ("fit_even_blocks", fitting),
            ("withheld_odd_blocks", ~fitting),
        ]:
            norms = np.linalg.norm(errors[mask], axis=1)
            metrics[role] = {
                "windows": int(mask.sum()),
                "residual_vector_rms_m_s": float(
                    np.sqrt(np.square(errors[mask]).sum(1).mean())
                ),
                "residual_norm_p50_p90_max_m_s": np.r_[
                    np.percentile(norms, [50, 90]), norms.max()
                ].tolist(),
                "visual_velocity_change_rms_m_s": float(
                    np.sqrt(np.square(visual[mask]).sum(1).mean())
                ),
            }
        result[name] = {
            "metric_scale_ratio": float(values[0]),
            "accelerometer_bias_m_s2": values[1:4].tolist(),
            "metrics": metrics,
        }
    result["fit_diagnostics"] = {
        "fixed_scale_optimizer_success": bool(fixed.success),
        "free_scale_optimizer_success": bool(free.success),
        "free_scale_jacobian_singular_values": np.linalg.svd(
            free.jac, compute_uv=False
        ).tolist(),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--gyro-check", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    alignment = json.loads(args.alignment.read_text())
    gyro = json.loads(args.gyro_check.read_text())
    audit = json.loads(args.audit.read_text())
    archive_path = args.audit.with_suffix(".npz")
    archive = np.load(archive_path)
    topic = audit["topics"]["/imu/data_raw"]
    trajectory = alignment["trajectory"]
    times = np.array([row["camera_stamp_s"] for row in trajectory])
    origin = float(times[0])
    times -= origin
    stamps = (
        archive[topic["array_key"] + "_timestamps_ns"][
            :, audit["timestamp_columns"].index("header_time_ns")
        ]
        * 1e-9
        - origin
    )
    acceleration = archive[topic["array_key"] + "_values"][
        :, [topic["columns"].index("linear_acceleration." + axis) for axis in "xyz"]
    ]
    positions = np.array([row["camera_position_world_m"] for row in trajectory])
    rotations = np.array([row["rotation_world_camera"] for row in trajectory])
    calibration = yaml.safe_load(args.calibration.read_text())["cam0"]
    manifest = {
        "declared_utc": datetime.now(UTC).isoformat(),
        "source_hashes": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                args.alignment,
                args.gyro_check,
                args.audit,
                archive_path,
                args.calibration,
                Path(__file__),
            ]
        },
        "split": "Even five-second blocks fit bias/scale; odd blocks check. Same visual rotation and fitted gyro alignment, so this is a conditional acceleration consistency check.",
        "window_choice": "Greedy registered frames at least 0.45 s apart, retain triples with both intervals at most 0.75 s. Triangular integration step at most 0.01 s.",
        "gravity_world_m_s2": [0, 0, -9.80665],
        "robust_loss_scale_m_s": 0.1,
        "scale_ratio_bounds": [0.1, 3],
        "lever_arm": "Historical T_cam_imu translation, unmodified. Camera center is converted to IMU center.",
        "scope": "Diagnostic consistency, not validated position/velocity labels. Accelerometer bias and map tilt can be confounded; inspect fit conditioning and held-out errors before tuning any plant.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output / "source.py").write_text(Path(__file__).read_text())
    data = windows(
        times,
        positions,
        rotations,
        stamps,
        acceleration,
        np.array(gyro["rotation_camera_imu"]),
        np.array(calibration["T_cam_imu"])[:3, 3],
        gyro["camera_to_imu_timestamp_offset_s"],
    )
    report = {
        **manifest,
        "gate_metric_scale": alignment["metric_scale"],
        "comparison": compare(data),
    }
    np.savez_compressed(args.output / "windows.npz", **data)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
