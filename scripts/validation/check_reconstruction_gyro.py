"""Check offline camera rotations against recorded IMU increments.

Even five-second blocks fit camera/IMU rotation, timestamp offset and gyro bias;
odd blocks check the frozen fit. This never changes deployment calibration.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def integrate(
    intervals: np.ndarray, stamps: np.ndarray, rates: np.ndarray, bias: np.ndarray
) -> Rotation:
    steps = max(1, int(np.ceil(np.diff(intervals, axis=1).max() / 0.01)))
    grid = intervals[:, :1] + np.diff(intervals, axis=1) * np.linspace(0, 1, steps + 1)
    samples = np.stack([np.interp(grid, stamps, axis) for axis in rates.T], axis=-1)
    increments = (samples[:, :-1] + samples[:, 1:]) / 2 - bias
    increments *= np.diff(grid, axis=1)[..., None]
    rotation = np.tile(np.eye(3), (len(intervals), 1, 1))
    for step in range(steps):
        rotation = rotation @ Rotation.from_rotvec(increments[:, step]).as_matrix()
    return Rotation.from_matrix(rotation)


def residual(
    values: np.ndarray,
    intervals: np.ndarray,
    visual: Rotation,
    stamps: np.ndarray,
    rates: np.ndarray,
) -> np.ndarray:
    camera_imu = Rotation.from_rotvec(values[:3]).as_matrix()
    imu = integrate(intervals + values[3], stamps, rates, values[4:7])
    prediction = camera_imu @ imu.as_matrix() @ camera_imu.T
    return (
        Rotation.from_matrix(visual.inv().as_matrix() @ prediction).as_rotvec().ravel()
    )


def fit(
    initial: np.ndarray,
    intervals: np.ndarray,
    visual: Rotation,
    stamps: np.ndarray,
    rates: np.ndarray,
    fitting: np.ndarray,
) -> dict:
    result = least_squares(
        residual,
        initial,
        args=(intervals[fitting], visual[fitting], stamps, rates),
        loss="soft_l1",
        f_scale=np.deg2rad(1),
        bounds=(
            np.r_[[-np.inf] * 3, -0.1, [-0.05] * 3],
            np.r_[[np.inf] * 3, 0.1, [0.05] * 3],
        ),
        max_nfev=100,
        x_scale="jac",
    )
    reports = {}
    for label, values in [("prior", initial), ("fitted", result.x)]:
        errors = np.linalg.norm(
            residual(values, intervals, visual, stamps, rates).reshape(-1, 3), axis=1
        )
        reports[label] = {}
        for role, mask in [
            ("fit_even_blocks", fitting),
            ("withheld_odd_blocks", ~fitting),
        ]:
            degrees = np.rad2deg(errors[mask])
            reports[label][role] = {
                "intervals": int(mask.sum()),
                "rms_deg": float(np.sqrt(np.square(degrees).mean())),
                "p50_p90_max_deg": np.r_[
                    np.percentile(degrees, [50, 90]), degrees.max()
                ].tolist(),
            }
    return {
        "optimizer_success": bool(result.success),
        "optimizer_message": result.message,
        "optimizer_evaluations": result.nfev,
        "jacobian_singular_values": np.linalg.svd(
            result.jac, compute_uv=False
        ).tolist(),
        "parameters_rotation_vector_offset_bias": result.x.tolist(),
        "rotation_camera_imu": Rotation.from_rotvec(result.x[:3]).as_matrix().tolist(),
        "camera_to_imu_timestamp_offset_s": float(result.x[3]),
        "gyro_bias_rad_s": result.x[4:7].tolist(),
        "rotation_change_from_prior_deg": float(
            np.rad2deg(
                Rotation.from_matrix(
                    Rotation.from_rotvec(initial[:3]).as_matrix().T
                    @ Rotation.from_rotvec(result.x[:3]).as_matrix()
                ).magnitude()
            )
        ),
        "metrics": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument(
        "--frozen-fit",
        type=Path,
        help="Previous report: check every interval without fitting this bag",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    reconstruction = json.loads(args.reconstruction.read_text())
    component = max(
        reconstruction["components"], key=lambda row: row["registered_images"]
    )
    images = {row["name"]: row for row in json.loads(args.images.read_text())}
    poses = sorted(
        component["poses"], key=lambda row: images[row["name"]]["header_stamp_s"]
    )
    times = np.array([images[row["name"]]["header_stamp_s"] for row in poses])
    origin = float(times[0])
    times -= origin
    rotations = Rotation.from_matrix(
        np.array([row["rotation_camera_reconstruction"] for row in poses])
    ).inv()
    intervals = np.column_stack([times[:-1], times[1:]])
    visual = Rotation.from_matrix(
        rotations[:-1].inv().as_matrix() @ rotations[1:].as_matrix()
    )
    audit = json.loads(args.audit.read_text())
    topic = audit["topics"]["/imu/data_raw"]
    archive_path = args.audit.with_suffix(".npz")
    archive = np.load(archive_path)
    stamp_column = audit["timestamp_columns"].index("header_time_ns")
    stamps = (
        archive[topic["array_key"] + "_timestamps_ns"][:, stamp_column] * 1e-9 - origin
    )
    rates = archive[topic["array_key"] + "_values"][
        :, [topic["columns"].index("angular_velocity." + axis) for axis in "xyz"]
    ]
    assert np.isfinite(rates).all() and np.all(np.diff(stamps) > 0)
    # Require complete IMU coverage throughout the declared offset search range.
    duration = np.diff(intervals, axis=1).ravel()
    valid = (
        (duration >= 0.05)
        & (duration <= 1)
        & (intervals[:, 0] - 0.1 >= stamps[0])
        & (intervals[:, 1] + 0.1 <= stamps[-1])
    )
    intervals, visual = intervals[valid], visual[valid]
    fitting = (np.floor(intervals.mean(1) / 5).astype(int) % 2) == 0
    assert fitting.sum() >= 10 and (~fitting).sum() >= 10
    calibration = yaml.safe_load(args.calibration.read_text())["cam0"]
    initial = np.r_[
        Rotation.from_matrix(np.array(calibration["T_cam_imu"])[:3, :3]).as_rotvec(),
        calibration["timeshift_cam_imu"],
        np.zeros(3),
    ]
    manifest = {
        "declared_utc": datetime.now(timezone.utc).isoformat(),
        "source_hashes": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                args.reconstruction,
                args.images,
                args.audit,
                archive_path,
                args.calibration,
                Path(__file__),
            ]
        },
        "selected_component": component["component"],
        "intervals": len(intervals),
        "split": "Even five-second blocks fit; odd blocks withheld. Blocks start at first registered camera stamp.",
        "interval_duration_bounds_s": [0.05, 1],
        "timestamp_offset_bounds_s": [-0.1, 0.1],
        "bias_bounds_rad_s": [-0.05, 0.05],
        "integration_max_step_s": 0.01,
        "robust_loss_scale_deg": 1,
        "timestamp_equation": "imu_time = camera_header_time + offset",
        "scope": "Rotation consistency only; no position ground truth, scale or deployment-calibration update. Offset is empirical stream alignment and may include sensor/filter delay.",
    }
    if args.frozen_fit:
        manifest["source_hashes"][str(args.frozen_fit)] = hashlib.sha256(
            args.frozen_fit.read_bytes()
        ).hexdigest()
        manifest["split"] = (
            "Entire bag withheld from the supplied frozen camera/IMU fit; no optimizer runs on this bag."
        )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output / "source.py").write_text(Path(__file__).read_text())
    if args.frozen_fit:
        frozen = json.loads(args.frozen_fit.read_text())
        values = np.array(frozen["parameters_rotation_vector_offset_bias"])
        errors = np.rad2deg(
            np.linalg.norm(
                residual(values, intervals, visual, stamps, rates).reshape(-1, 3),
                axis=1,
            )
        )
        report = {
            "optimizer_was_run": False,
            "parameters_rotation_vector_offset_bias": values.tolist(),
            "rotation_camera_imu": frozen["rotation_camera_imu"],
            "camera_to_imu_timestamp_offset_s": frozen[
                "camera_to_imu_timestamp_offset_s"
            ],
            "gyro_bias_rad_s": frozen["gyro_bias_rad_s"],
            "metrics": {
                "entire_bag_withheld": {
                    "intervals": len(errors),
                    "rms_deg": float(np.sqrt(np.square(errors).mean())),
                    "p50_p90_max_deg": np.r_[
                        np.percentile(errors, [50, 90]), errors.max()
                    ].tolist(),
                }
            },
        }
    else:
        report = fit(initial, intervals, visual, stamps, rates, fitting)
    report.update(manifest)
    report["observed_increment_p50_p90_max_deg"] = np.r_[
        np.percentile(np.rad2deg(visual.magnitude()), [50, 90]),
        np.rad2deg(visual.magnitude()).max(),
    ].tolist()
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
