"""Test the native plant's horizontal linear-drag model with offline camera motion.

Fit one coefficient and two sensor offsets on even blocks of the first bag;
check odd blocks and every interval of the second bag with frozen parameters.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np
import yaml
from scipy.integrate import trapezoid
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


def samples(
    times: np.ndarray,
    positions: np.ndarray,
    rotations: np.ndarray,
    stamps: np.ndarray,
    force: np.ndarray,
    camera_imu: np.ndarray,
    lever: np.ndarray,
    offset: float,
) -> dict:
    selected = [0]
    for index in range(1, len(times)):
        if times[index] - times[selected[-1]] >= 0.45:
            selected.append(index)
    interpolation = Slerp(times, Rotation.from_matrix(rotations))
    imu_positions = positions + rotations @ lever
    rows = []
    for first, last in pairwise(selected):
        t0, t1 = times[[first, last]]
        duration = t1 - t0
        if duration > 0.75 or t0 + offset < stamps[0] or t1 + offset > stamps[-1]:
            continue
        grid = np.linspace(t0, t1, int(np.ceil(duration / 0.01)) + 1)
        world_imu = interpolation(grid).as_matrix() @ camera_imu
        velocity_world = (imu_positions[last] - imu_positions[first]) / duration
        velocity_body = np.einsum("nji,j->ni", world_imu, velocity_world)
        measured = np.stack(
            [np.interp(grid + offset, stamps, axis) for axis in force.T], axis=-1
        )
        rows.append(
            (
                (t0 + t1) / 2,
                trapezoid(velocity_body, grid, axis=0) / duration,
                trapezoid(measured, grid, axis=0) / duration,
            )
        )
    assert len(rows) >= 20
    return {
        "times": np.array([row[0] for row in rows]),
        "velocity_body": np.array([row[1] for row in rows]),
        "specific_force": np.array([row[2] for row in rows]),
    }


def residual(values: np.ndarray, data: dict) -> np.ndarray:
    return (
        -values[0] * data["velocity_body"][:, :2]
        + values[1:3]
        - data["specific_force"][:, :2]
    )


def fit(data: dict, fitting: np.ndarray) -> dict:
    result = least_squares(
        lambda values: residual(values, data)[fitting].ravel(),
        [0.3, 0, 0],
        bounds=([0, -np.inf, -np.inf], [np.inf, np.inf, np.inf]),
        loss="soft_l1",
        f_scale=0.1,
    )
    return {
        "parameters_drag_bias_x_bias_y": result.x.tolist(),
        "optimizer_success": bool(result.success),
        "jacobian_singular_values": np.linalg.svd(
            result.jac, compute_uv=False
        ).tolist(),
    }


def measure(values: np.ndarray, data: dict, selected: np.ndarray) -> dict:
    errors = residual(values, data)[selected]
    velocity = data["velocity_body"][selected]
    force = data["specific_force"][selected, :2]
    return {
        "intervals": int(selected.sum()),
        "horizontal_velocity_rms_m_s": np.sqrt(
            np.square(velocity[:, :2]).mean(0)
        ).tolist(),
        "horizontal_velocity_p05_p95_m_s": np.percentile(
            velocity[:, :2], [5, 95], axis=0
        ).tolist(),
        "horizontal_specific_force_std_m_s2": force.std(0).tolist(),
        "horizontal_residual_rms_m_s2": np.sqrt(np.square(errors).mean(0)).tolist(),
        "vector_residual_rms_m_s2": float(np.sqrt(np.square(errors).sum(1).mean())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["alignment", "gyro-check", "audit"]:
        parser.add_argument("--" + name, type=Path, nargs=2, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = [
        *args.alignment,
        *args.gyro_check,
        *args.audit,
        *(path.with_suffix(".npz") for path in args.audit),
        args.calibration,
        Path(__file__),
    ]
    manifest = {
        "declared_utc": datetime.now(UTC).isoformat(),
        "source_hashes": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs
        },
        "selection": "Even 5 s blocks of first bag fit; odd blocks and entire second bag withheld. Gate-derived metric scales remain fixed for both bags.",
        "model": "f_body_xy = -drag_per_s * v_body_xy + constant_sensor_offset_xy",
        "scope": "Diagnostic model check only. Camera errors, body-frame alignment, IMU/COM displacement and interval-averaged velocity approximation limit identification. No plant or DR range is changed.",
        "intervals": "Greedy registered frames 0.45 to 0.75 s apart; quadrature at most 0.01 s. No gate-error-based sample filtering.",
        "robust_loss_scale_m_s2": 0.1,
        "baselines": "Nominal 0.30/s and zero drag each fit their own two offsets on the same training blocks; all parameters remain frozen on both held-out sets.",
        "bootstrap": "200 resamples of whole fitting five-second blocks, seed20260920. Conditional on the inferred camera trajectory and model; not physical parameter coverage.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output / "source.py").write_text(Path(__file__).read_text())
    calibration = yaml.safe_load(args.calibration.read_text())["cam0"]
    bags = []
    for alignment_path, gyro_path, audit_path in zip(
        args.alignment, args.gyro_check, args.audit
    ):
        trajectory = json.loads(alignment_path.read_text())["trajectory"]
        gyro = json.loads(gyro_path.read_text())
        audit = json.loads(audit_path.read_text())
        archive = np.load(audit_path.with_suffix(".npz"))
        topic = audit["topics"]["/imu/data_raw"]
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
        force = archive[topic["array_key"] + "_values"][
            :, [topic["columns"].index("linear_acceleration." + axis) for axis in "xyz"]
        ]
        data = samples(
            times,
            np.array([row["camera_position_world_m"] for row in trajectory]),
            np.array([row["rotation_world_camera"] for row in trajectory]),
            stamps,
            force,
            np.array(gyro["rotation_camera_imu"]),
            np.array(calibration["T_cam_imu"])[:3, 3],
            gyro["camera_to_imu_timestamp_offset_s"],
        )
        np.savez_compressed(args.output / f"bag_{len(bags)}.npz", **data)
        bags.append(data)
    fitting = np.floor(bags[0]["times"] / 5).astype(int) % 2 == 0
    fitted = fit(bags[0], fitting)
    values = np.array(fitted["parameters_drag_bias_x_bias_y"])
    block_ids = np.floor(bags[0]["times"] / 5).astype(int)
    blocks = np.unique(block_ids[fitting])
    generator = np.random.default_rng(20260920)
    bootstrap = []
    for _ in range(200):
        indices = np.concatenate(
            [
                np.flatnonzero(block_ids == block)
                for block in generator.choice(blocks, len(blocks), replace=True)
            ]
        )
        sampled = {key: value[indices] for key, value in bags[0].items()}
        bootstrap.append(fit(sampled, np.ones(len(indices), dtype=bool)))
    comparisons = {}
    for name, parameters in [
        ("fitted", values),
        ("native_nominal_drag_refit_offsets", np.r_[0.3, values[1:]]),
        ("zero_drag_refit_offsets", np.r_[0, values[1:]]),
    ]:
        if name != "fitted":
            drag = parameters[0]
            offsets = least_squares(
                lambda bias, drag=drag: residual(np.r_[drag, bias], bags[0])[
                    fitting
                ].ravel(),
                values[1:],
                loss="soft_l1",
                f_scale=0.1,
            )
            parameters[1:] = offsets.x
        comparisons[name] = {
            "parameters": parameters.tolist(),
            "fit_even_blocks": measure(parameters, bags[0], fitting),
            "withheld_odd_blocks": measure(parameters, bags[0], ~fitting),
            "entire_second_bag_withheld": measure(
                parameters, bags[1], np.ones(len(bags[1]["times"]), dtype=bool)
            ),
        }
    report = {
        **manifest,
        "fit": fitted,
        "comparison": comparisons,
        "bootstrap_results": bootstrap,
        "conditional_drag_percentiles_2p5_50_97p5": np.percentile(
            [row["parameters_drag_bias_x_bias_y"][0] for row in bootstrap],
            [2.5, 50, 97.5],
        ).tolist(),
        "bootstrap_optimizer_failures": sum(
            not row["optimizer_success"] for row in bootstrap
        ),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
