"""Deterministic appearance and calibrated projected aperture labels."""

import numpy as np

from flightstack_sim.calibration import arducam_mount
from flightstack_sim.scoring import Course
from flightstack_sim.visual_dataset import appearance, project_gates


def course() -> Course:
    return Course(
        np.array(
            [[5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [-5.0, 0.0, 0.0], [5.0, -5.0, 0.0]]
        ),
        np.tile([1.0, 0.0, 0.0], (4, 1)),
        ["front", "lap_duplicate", "behind", "clipped"],
        set(),
        np.array([0.75, 0.75]),
        np.array([1.35, 1.35]),
        [],
    )


def test_seed_time_bucket_is_independent_of_capture_frequency() -> None:
    first = appearance(12, 4.01, 2.0)
    assert first == appearance(12, 5.99, 2.0)
    assert first != appearance(12, 6.0, 2.0)
    assert first != appearance(13, 4.01, 2.0)
    assert all(0.05 <= value <= 0.65 for value in first.ground_rgb)


def test_projection_respects_mount_and_deduplicates_laps_without_claiming_occlusion() -> (
    None
):
    mount = arducam_mount(0.0)
    mount[:3, 3] = 0
    k = np.array([[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]])
    labels = project_gates(course(), mount, k, 640, 360)
    assert [label["gate_id"] for label in labels] == ["front", "behind", "clipped"]
    assert labels[0]["all_corners_in_frame"]
    np.testing.assert_allclose(labels[0]["bbox_xyxy"], [272.0, 132.0, 368.0, 228.0])
    assert not labels[1]["all_corners_positive_depth"]
    assert labels[1]["bbox_xyxy"] is None
    assert labels[2]["clipped"] and labels[2]["bbox_overlaps_image"]
    assert all(
        label["visibility_scope"] == "geometric_only"
        and not label["occlusion_verified"]
        for label in labels
    )
