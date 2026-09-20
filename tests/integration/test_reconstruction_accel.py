"""Specific-force integration with known metric motion and a rotating lever arm."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/validation"))
from check_reconstruction_accel import compare, windows


def test_metric_scale_and_bias_recovery_with_lever_arm() -> None:
    times = np.arange(0, 30, 0.5)
    positions = np.stack(
        [np.sin(0.7 * times), 0.3 * np.cos(0.5 * times), 1 + 0.2 * np.sin(0.9 * times)],
        axis=-1,
    )
    base = Rotation.from_euler("xyz", [0.4, -0.3, 1.2]).as_matrix()
    rotations = Rotation.from_euler("z", 0.2 * times[:, None]).as_matrix() @ base
    camera_imu = Rotation.from_euler("xyz", [1.3, -0.2, 1.7]).as_matrix()
    offset, lever = -0.017, np.array([0.02, -0.03, -0.08])
    bias = np.array([0.03, -0.01, 0.05])
    camera_stamps = np.arange(-0.1, 30.1, 0.01)
    camera_rotation = (
        Rotation.from_euler("z", 0.2 * camera_stamps[:, None]).as_matrix() @ base
    )
    camera_acceleration = np.stack(
        [
            -0.49 * np.sin(0.7 * camera_stamps),
            -0.075 * np.cos(0.5 * camera_stamps),
            -0.162 * np.sin(0.9 * camera_stamps),
        ],
        axis=-1,
    )
    lever_position = camera_rotation @ lever
    lever_acceleration = lever_position * np.array([-0.04, -0.04, 0])
    world_imu = camera_rotation @ camera_imu
    specific_force = (
        np.einsum(
            "nji,nj->ni",
            world_imu,
            camera_acceleration + lever_acceleration + [0, 0, 9.80665],
        )
        + bias
    )
    data = windows(
        times,
        positions * 1.2,
        rotations,
        camera_stamps + offset,
        specific_force,
        camera_imu,
        lever,
        offset,
    )
    result = compare(data)
    fitted = result["fit_scale_and_bias"]
    assert result["fit_diagnostics"]["free_scale_optimizer_success"]
    assert abs(fitted["metric_scale_ratio"] - 1 / 1.2) < 1e-4
    assert np.linalg.norm(np.array(fitted["accelerometer_bias_m_s2"]) - bias) < 1e-4
    assert fitted["metrics"]["withheld_odd_blocks"]["residual_vector_rms_m_s"] < 1e-4
