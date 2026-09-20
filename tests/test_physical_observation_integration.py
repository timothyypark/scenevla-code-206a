# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Paired Kalibr/OpenCV projection and recording-driven causal state history."""

from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from hardware.dynamics.physical_observations import (
    CALIBRATION,
    PhysicalCamera,
    PhysicalStateHistory,
    physical_actor_observation,
)


def test_paired_calibration_matches_opencv_and_actor_layout() -> None:
    camera = PhysicalCamera("cpu", dtype=torch.float64)
    source = yaml.safe_load(CALIBRATION.read_text())["cam0"]
    transform = np.array(source["T_cam_imu"])
    rng = np.random.default_rng(20260920)
    optical = rng.uniform([-0.6, -0.3, 2], [0.6, 0.3, 12], (200, 3))
    body = (optical - transform[:3, 3]) @ transform[:3, :3]
    fx, fy, cx, cy = source["intrinsics"]
    intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    rotation, _ = cv2.Rodrigues(transform[:3, :3])
    pixels, _ = cv2.projectPoints(
        body,
        rotation,
        transform[:3, 3],
        intrinsic,
        np.array(source["distortion_coeffs"]),
    )
    expected = 2 * pixels[:, 0] / np.array(source["resolution"]) - 1
    actual = camera.project(torch.from_numpy(body)).numpy()
    np.testing.assert_allclose(actual[:, :2], expected, atol=1e-10)
    assert (actual[:, 2] == 1).all()
    behind = (-optical - transform[:3, 3]) @ transform[:3, :3]
    assert (camera.project(torch.from_numpy(behind)) == 0).all()
    observation = physical_actor_observation(
        torch.tensor([[0, 0, -1.0]]),
        torch.tensor([[0.1, 0.2, 0.3]]),
        torch.tensor([[1, 2, 3.0]]),
        torch.from_numpy(actual[:8])[None],
        torch.tensor([[0.04, 0.002]]),
        torch.tensor([[0.1, -0.2, 0.3, -0.4]]),
    )
    assert observation.shape == (1, 39)
    np.testing.assert_allclose(observation[0, 3:9], [0.1, 0.2, 0.3, 1, 2, 3])
    np.testing.assert_allclose(observation[0, 33:], [0.04, 0.002, 0.1, -0.2, 0.3, -0.4])


def test_actual_joint_ages_use_past_state_and_reset_history() -> None:
    trace_path = (
        Path(__file__).parents[1]
        / "hardware/calibrations/aigp_drone691460/sensor_timing/flight_20260918_224118.npz"
    )
    with np.load(trace_path) as trace:
        recorded = trace["age_s"]
        indices = np.unique(
            np.r_[
                np.linspace(0, len(recorded) - 1, 512).astype(int),
                recorded.argmax(0),
                recorded.argmin(0),
            ]
        )
        ages = torch.tensor(recorded[indices])
    history = PhysicalStateHistory(len(ages), 0.002, "cpu")
    state = torch.zeros(len(ages), 13)
    state[:, 3] = 1
    history.initialize_resets(state)
    # A linear trajectory makes the sampled time observable from position.
    for step in range(history.length):
        state[:, 0] = step * history.dt
        history.record(state)
    state[:, 0] = history.length * history.dt
    for channel in range(2):
        delayed, used_age = history.sample(ages[:, channel], state)
        np.testing.assert_allclose(delayed[:, 0], state[:, 0] - used_age, atol=3e-7)
        assert (used_age >= ages[:, channel] - 1e-7).all()
        assert (used_age - ages[:, channel] < history.dt + 1e-7).all()
    history.pending_reset[0] = True
    state[0, 0] = 42
    history.initialize_resets(state)
    assert (history.values[:, 0, 0] == 42).all()
