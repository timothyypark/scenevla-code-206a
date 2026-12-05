"""Integrate image-frame decoding, path interpolation and swept scene geometry."""

import numpy as np
from scipy.spatial.transform import Rotation

from drone_vla.trajectory_validation import Geometry
from drone_vla.waypoint_execution import Executor, Snapshot


def test_executor_splices_timestamped_plans_and_holds() -> None:
    geometry = Geometry(
        {
            "boxes": [
                {"center": [0.4, 0.36, 1], "rotation": np.eye(3), "half": [0.02] * 3}
            ],
            "lower": [-2, -2, 0],
            "upper": [2, 2, 2],
            "apertures": [],
        }
    )
    yaw = np.pi / 2
    pose = np.r_[0, 0, 1, np.roll(Rotation.from_euler("z", yaw).as_quat(), 1)]
    runner = Executor(np.r_[pose[:3], yaw], geometry, 0.05)
    rows = np.zeros((3, 4))
    rows[:, 0] = [0.12, 0.24, 0.36]
    snap = Snapshot("flight", 0, 1.0, pose)
    runner.pending = snap
    assert runner.accept("old", 0, rows, 4.0, pose, "hover") == "superseded"
    assert runner.accept("flight", 0, rows, 4.0, pose, "hover") == "accepted"
    np.testing.assert_allclose(runner.sample(4.5).pose[:3], [0, 0.12, 1], atol=1e-6)
    np.testing.assert_allclose(runner.sample(10).velocity, 0)
    runner.pending = snap
    assert runner.accept("flight", 0, rows, 4.0, pose, "continuous") == "expired"
    pose = pose.copy()
    pose[1] = 0.36
    runner.pending = Snapshot("flight", 1, 10.0, pose)
    rows[:, 0], rows[:, 1] = 0, -np.array([0.1, 0.22, 0.4])
    assert (
        runner.accept("flight", 1, rows, 10.0, pose, "hover") == "obstructed reference"
    )
    np.testing.assert_allclose(runner.sample(11).pose[:3], [0, 0.36, 1], atol=1e-6)
