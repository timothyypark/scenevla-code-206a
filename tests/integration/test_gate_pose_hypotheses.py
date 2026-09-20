"""Recorded camera calibration through real OpenCV projection and planar PnP."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/validation"))
from audit_mcap_gate_observations import pose_hypotheses


@pytest.mark.parametrize(
    "rotation", [[3.0, 0.1, 0.0], [2.4, 0.3, 0.0], [3.0, 0.0, 0.7]]
)
def test_recorded_distortion_and_square_order_recover_known_pose(
    rotation: list[float],
) -> None:
    path = (
        Path(__file__).parents[2]
        / "docs/validation_20260920/gate_observations/flight_20260920_004257.json"
    )
    recorded = json.loads(path.read_text())
    camera = np.array(recorded["camera_matrix_from_recorded_camera_info"])
    distortion = np.array(recorded["distortion_from_recorded_camera_info"])
    square = np.array(
        [[-0.75, 0.75, 0.0], [0.75, 0.75, 0.0], [0.75, -0.75, 0.0], [-0.75, -0.75, 0.0]]
    )
    translation = np.array([0.4, -0.2, 6.0])
    pixels = cv2.projectPoints(
        square, np.array(rotation), translation, camera, distortion
    )[0].reshape(4, 2)
    poses = pose_hypotheses(pixels, camera, distortion)
    assert len(poses) == 2
    errors = [
        np.linalg.norm(np.array(pose["center_camera_m"]) - translation)
        for pose in poses
    ]
    assert min(errors) < 1e-6
    assert poses[0]["reprojection_rms_px"] < 1e-5
