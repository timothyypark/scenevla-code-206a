"""Survey geometry through camera projection, planar PnP and global map matching."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/validation"))
from align_reconstruction_gate_map import align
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


def test_multiframe_map_alignment_recovers_scale_and_withheld_projection() -> None:
    source = (
        Path(__file__).parents[2]
        / "docs/validation_20260920/gate_observations/flight_20260920_004257.json"
    )
    recorded = json.loads(source.read_text())
    camera = np.array(recorded["camera_matrix_from_recorded_camera_info"])
    distortion = np.array(recorded["distortion_from_recorded_camera_info"])
    geometry = map_geometry(TRACK)
    world_reconstruction = Rotation.from_euler("xyz", [0.2, -0.15, 0.7]).as_matrix()
    translation, scale = np.array([10, -5, 3]), 2.4
    pitch = np.deg2rad(22.35)
    camera_world = np.array(
        [
            [1, 0, 0],
            [0, np.sin(pitch), -np.cos(pitch)],
            [0, np.cos(pitch), np.sin(pitch)],
        ]
    )
    frames, hypotheses, positions, rotations = [], [], [], []
    for sample, position in enumerate(
        [[-9, 14, 1.3], [-8.9, 16, 1.3], [-8.7, 18, 1.35]]
    ):
        position = np.array(position)
        candidates = []
        for world in geometry[3][:3]:
            pixels = canon(
                cv2.projectPoints(
                    world,
                    cv2.Rodrigues(camera_world)[0],
                    -camera_world @ position,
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
        frames.append({"sample": sample, "candidates": candidates})
        hypotheses.append(solve_frame(candidates, camera, distortion, geometry))
        positions.append(world_reconstruction.T @ (position - translation) / scale)
        rotations.append(world_reconstruction.T @ camera_world.T)
    result = align(
        np.array(positions),
        np.array(rotations),
        frames,
        hypotheses,
        geometry[3],
        camera,
        distortion,
    )
    assert abs(result["metric_scale"] - scale) < 1e-5
    assert result["metrics"]["fit_even"]["capped_mean_frame_rms_px"] < 1e-3
    assert result["metrics"]["withheld_odd"]["capped_mean_frame_rms_px"] < 1e-3
    np.testing.assert_allclose(
        result["selected_parameters"][3:6], translation, atol=1e-5
    )
