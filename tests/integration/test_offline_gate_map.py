"""Survey geometry through camera projection, planar PnP and global map matching."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/validation"))
from audit_mcap_gate_observations import pose_hypotheses
from localize_gate_map import map_geometry, solve_frame
from physical_policy_adapter import TRACK

from drone_racer.perception.gatenet_live import canon


def test_survey_association_recovers_camera_and_predicts_withheld_gate() -> None:
    path = (
        Path(__file__).parents[2]
        / "docs/validation_20260920/gate_observations/flight_20260920_004257.json"
    )
    recorded = json.loads(path.read_text())
    camera = np.array(recorded["camera_matrix_from_recorded_camera_info"])
    distortion = np.array(recorded["distortion_from_recorded_camera_info"])
    geometry = map_geometry(TRACK)
    position = np.array([-9.0, 14.0, 1.3])
    pitch = np.deg2rad(22.35)
    rotation = np.array(
        [
            [1, 0, 0],
            [0, np.sin(pitch), -np.cos(pitch)],
            [0, np.cos(pitch), np.sin(pitch)],
        ]
    )
    assert np.isclose(np.linalg.det(rotation), 1)
    candidates = []
    for world in geometry[3][:3]:
        pixels = canon(
            cv2.projectPoints(
                world,
                cv2.Rodrigues(rotation)[0],
                -rotation @ position,
                camera,
                distortion,
            )[0].reshape(4, 2)
        )
        candidates.append(
            {
                "corners_px": pixels.tolist(),
                "pose_hypotheses": pose_hypotheses(pixels, camera, distortion),
            }
        )
    report = solve_frame(candidates, camera, distortion, geometry)
    best = report["alternatives"][0]
    assert np.linalg.norm(np.array(best["camera_position_world_m"]) - position) < 1e-3
    assert max(best["fit_reprojection_rms_px"]) < 1e-3
    assert max(best["withheld_reprojection_rms_px"]) < 1e-3
    assert set(best["fit_gate_ids"]) == {"G1", "G2"}
    assert best["withheld_gate_ids"] == ["G3"]
    assert (
        solve_frame(candidates[:1], camera, distortion, geometry)["status"]
        == "insufficient_openings"
    )
