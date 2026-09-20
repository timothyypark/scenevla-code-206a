"""Camera/gyro frame and timestamp recovery against independent ODE integration."""

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/validation"))
from check_reconstruction_gyro import fit


def test_recovers_camera_mount_time_offset_and_bias() -> None:
    def rates(time: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                0.2 * np.sin(0.7 * time),
                0.25 * np.cos(0.9 * time),
                0.3 * np.sin(0.5 * time),
            ],
            axis=-1,
        )

    def derivative(time: float, matrix: np.ndarray) -> np.ndarray:
        x, y, z = rates(np.asarray(time))
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return (matrix.reshape(3, 3) @ skew).ravel()

    truth = solve_ivp(
        derivative,
        (-1, 31),
        np.eye(3).ravel(),
        rtol=1e-10,
        atol=1e-12,
        dense_output=True,
    )
    assert truth.success and truth.sol is not None
    camera_imu = Rotation.from_euler("xyz", [1.3, -0.2, 1.7]).as_matrix()
    offset, bias = -0.023, np.array([0.002, -0.001, 0.003])
    times = np.arange(0.5, 30, 0.5)
    world_imu = truth.sol(times + offset).T.reshape(-1, 3, 3)
    world_camera = world_imu @ camera_imu.T
    visual = Rotation.from_matrix(
        world_camera[:-1].transpose(0, 2, 1) @ world_camera[1:]
    )
    intervals = np.column_stack([times[:-1], times[1:]])
    stamps = np.arange(-1, 31, 0.01)
    fitting = np.floor(intervals.mean(1) / 5).astype(int) % 2 == 0
    initial = np.r_[
        Rotation.from_matrix(
            camera_imu @ Rotation.from_rotvec([0.03, -0.02, 0.01]).as_matrix()
        ).as_rotvec(),
        0,
        np.zeros(3),
    ]
    result = fit(initial, intervals, visual, stamps, rates(stamps) + bias, fitting)
    assert result["optimizer_success"]
    assert abs(result["camera_to_imu_timestamp_offset_s"] - offset) < 1e-4
    assert np.linalg.norm(np.array(result["gyro_bias_rad_s"]) - bias) < 1e-5
    rotation_error = Rotation.from_matrix(
        np.array(result["rotation_camera_imu"]) @ camera_imu.T
    ).magnitude()
    assert rotation_error < 1e-4
    assert result["metrics"]["fitted"]["withheld_odd_blocks"]["rms_deg"] < 0.001
