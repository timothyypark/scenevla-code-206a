"""Isaac pinhole calibration shared by rendering and ROS launch preparation."""

import json
from pathlib import Path

import numpy as np

from flightstack_sim.assets import asset_path


def camera_calibration(root: Path) -> dict:
    """Match the supplied primary USD camera: 640x360, 90-degree horizontal FOV."""
    rig = json.loads(asset_path("dual_camera_v6/sensor_rig.json").read_text())
    intrinsics = rig["intrinsics"]
    focal = 640 * intrinsics["usd_focal_length_mm"] / intrinsics["usd_horizontal_aperture_mm"]
    return {
        "T_cam_imu": np.asarray(rig["T_camera_optical_imu"]).tolist(),
        "camera_model": "pinhole",
        "distortion_model": "radtan",
        "distortion_coeffs": [0.0] * 4,
        "intrinsics": [focal, focal, 320.0, 180.0],
        "resolution": [640, 360],
        "rostopic": "/arducam/image_raw",
        "timeshift_cam_imu": 0.0,
    }


def write_camera_calibration(root: Path, path: Path) -> dict:
    """Write flow sequences accepted by both OpenCV FileStorage and Kalibr."""
    camera = camera_calibration(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("%YAML:1.0\ncam0:\n" + "".join(f"  {k}: {json.dumps(v)}\n" for k, v in camera.items()))
    return camera
