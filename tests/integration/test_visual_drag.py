"""Known body drag through camera motion, lever arm and asynchronous IMU stamps."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from drone_racer.vio.check_visual_drag import fit, measure, samples


def test_recovers_drag_from_moving_camera_and_recorded_body_force() -> None:
    times = np.arange(0.5, 30, 0.5)
    base = Rotation.from_euler("xyz", [0.4, -0.3, 1.2]).as_matrix()
    camera_imu = Rotation.from_euler("xyz", [1.3, -0.2, 1.7]).as_matrix()
    rotation = Rotation.from_euler("z", 0.2 * times[:, None]).as_matrix() @ base
    lever, velocity = np.array([0.02, -0.03, -0.08]), np.array([0.8, 0.4, 0])
    camera_position = times[:, None] * velocity - rotation @ lever
    camera_stamps = np.arange(0, 31, 0.01)
    body_rotation = (
        Rotation.from_euler("z", 0.2 * camera_stamps[:, None]).as_matrix()
        @ base
        @ camera_imu
    )
    body_velocity = np.einsum("nji,j->ni", body_rotation, velocity)
    force = -0.3 * body_velocity + [0.03, -0.01, 9.8]
    data = samples(
        times,
        camera_position,
        rotation,
        camera_stamps - 0.017,
        force,
        camera_imu,
        lever,
        -0.017,
    )
    fitting = np.floor(data["times"] / 5).astype(int) % 2 == 0
    result = fit(data, fitting)
    values = np.array(result["parameters_drag_bias_x_bias_y"])
    assert result["optimizer_success"]
    np.testing.assert_allclose(values, [0.3, 0.03, -0.01], atol=1e-5, rtol=0)
    assert measure(values, data, ~fitting)["vector_residual_rms_m_s2"] < 1e-5
