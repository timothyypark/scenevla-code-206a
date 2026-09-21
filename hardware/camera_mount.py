"""Archer optical mount: calibrated translation/yaw/roll, requested sim uptilt."""

from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def camera_mount(calibration: Path, uptilt_degrees: float = 20.0) -> np.ndarray:
    """Return body-FLU from optical-RDF without modifying hardware calibration."""
    mount = np.asarray(yaml.safe_load(calibration.read_text())["camera_imu"]["T_imu_cam"], dtype=float)
    forward = mount[:3, 2]
    yaw = np.arctan2(forward[1], forward[0])
    measured_tilt = np.arctan2(forward[2], np.linalg.norm(forward[:2]))
    pitch_axis = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    correction = Rotation.from_rotvec(pitch_axis * (measured_tilt - np.radians(uptilt_degrees)))
    mount[:3, :3] = correction.as_matrix() @ mount[:3, :3]
    return mount
