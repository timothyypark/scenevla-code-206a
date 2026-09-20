"""Survey -> grouped randomization -> collision, camera geometry and race reward."""

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from drone_racer.randomization.gates import perturb_gate_poses
from drone_racer.randomization.sensors import timing_traces, timing_window
from maps.course import PhysicalCourse
from train.rewards import REWARD, race_reward


@pytest.mark.parametrize("seed", [0, 31, 194])
def test_randomized_two_lap_course_has_one_physical_layout(seed: int) -> None:
    nominal, course = PhysicalCourse(), PhysicalCourse()
    course.randomize(seed, 0.25, np.deg2rad(8), 0.04)
    np.testing.assert_allclose(course.centers[:12], course.centers[12:], atol=1e-12)
    np.testing.assert_allclose(course.rotations[:12], course.rotations[12:], atol=1e-12)
    np.testing.assert_allclose(course.centers[8] - course.centers[9], [0, 0, 2.7])
    np.testing.assert_allclose(
        course.rotations[8, :, 0], -course.rotations[9, :, 0], atol=2e-6
    )
    np.testing.assert_array_equal(
        course.centers[course.virtual], nominal.centers[course.virtual]
    )
    assert not np.allclose(course.centers[0], nominal.centers[0])
    for gate in range(course.required):
        target, rotation = course.centers[gate].copy(), course.rotations[gate]
        previous, current = target - 0.2 * rotation[:, 0], target + 0.2 * rotation[:, 0]
        assert course.index == gate
        np.testing.assert_allclose(course.corners(target)[:4].mean(0), target)
        assert not course.contact(target, rotation)
        assert course.contact(target + 1.05 * rotation[:, 1], rotation) == (
            not course.virtual[gate]
        )
        assert not course.advance(current, previous)  # reverse crossing
        assert not course.advance(previous, previous)  # no crossing
        passed = course.advance(previous, current)
        assert passed and course.passed == gate + 1
        quaternion = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
        state = np.r_[current, quaternion, rotation[:, 0], np.zeros(3)]
        terms = race_reward(previous, state, target, rotation, passed, "", np.zeros(4))
        assert terms["gate"] == REWARD.gate_event
        failed = race_reward(
            previous, state, target, rotation, passed, "contact", np.zeros(4)
        )
        assert failed["gate"] == 0 and sum(failed.values()) <= REWARD.failure_event
        # Turning to the next target cannot add a distance discontinuity.
        assert terms["progress"] == pytest.approx(0, abs=1e-12)
        hovering = state.copy()
        hovering[:3] = target - rotation[:, 0]
        hovering[7:] = 0
        terms = race_reward(
            hovering[:3], hovering, target, rotation, False, "", np.zeros(4)
        )
        assert sum(terms.values()) < 0
    assert course.complete
    assert not course.advance(previous, current)
    course.randomize(seed, 0.25, np.deg2rad(8), 0.04)
    assert course.passed == 0 and not course.complete


def test_swept_opening_uses_intersection_and_rejects_frame_edges() -> None:
    course = PhysicalCourse()
    target, rotation = course.centers[0], course.rotations[0]
    # End point is outside, but the actual plane intersection is centered.
    assert course.advance(
        target + np.array([-1, -1, 0]) @ rotation.T,
        target + np.array([1, 1, 0]) @ rotation.T,
    )
    course = PhysicalCourse()
    assert not course.advance(
        target + np.array([-1, 0.76, 0]) @ rotation.T,
        target + np.array([1, 0.76, 0]) @ rotation.T,
    )
    assert course.passed == 0


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_stacked_randomization_keeps_ground_clearance_and_dtype(device: str) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    positions = torch.tensor(
        [[[2, 3, 0], [2, 3, 2.7], [2, 3, 0]]], dtype=torch.float64, device=device
    )
    quaternions = torch.tensor([[[1, 0, 0, 0]] * 3], dtype=torch.float64, device=device)
    sampled, _, _ = perturb_gate_poses(
        positions,
        quaternions,
        pos_bounds=((-1, 1),) * 3,
        scale_bounds=(0.9, 1.1),
        minimum_z=0,
    )
    assert sampled.dtype == positions.dtype
    assert sampled[..., 2].min() >= 0
    torch.testing.assert_close(
        sampled[:, 1] - sampled[:, 0], positions[:, 1] - positions[:, 0]
    )
    torch.testing.assert_close(sampled[:, 2], sampled[:, 0])


def test_real_bag_timing_replays_contiguous_pairs_without_split_leakage() -> None:
    training = dict(timing_traces("train", 602))
    heldout = dict(timing_traces("reserved", 602))
    assert set(training).isdisjoint(heldout)
    for seed in [1, 4, 9]:
        source, window = timing_window("train", 602, seed)
        name, start = source.split(":")
        np.testing.assert_array_equal(
            window, training[name][int(start) : int(start) + 602]
        )
        label, again = timing_window("train", 602, seed)
        assert label == source
        np.testing.assert_array_equal(window, again)
    with pytest.raises(AssertionError, match="too short"):
        timing_window("train", 1_000_000, 0)
