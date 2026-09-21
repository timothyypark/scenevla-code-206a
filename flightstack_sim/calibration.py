"""Isaac pinhole calibration shared by rendering and ROS launch preparation."""

import json
import math
from pathlib import Path

import numpy as np

from flightstack_sim.assets import asset_path

ARDUCAM_UPTILT_DEG = 10.0
ARDUCAM_PRIM = "Sensors/IMU/CameraOptical/PrimaryCamera"
FPV_PRIM = "Sensors/IMU/SecondaryCameraOptical/SecondaryCamera"


def arducam_mount(uptilt_deg: float = ARDUCAM_UPTILT_DEG) -> np.ndarray:
    """Body FLU from Arducam optical RDF; default to the user's 10-degree tilt."""
    rig = json.loads(asset_path("dual_camera_v6/sensor_rig.json").read_text())
    mount = np.asarray(rig["T_body_camera_optical"])
    sine, cosine = math.sin(math.radians(uptilt_deg)), math.cos(math.radians(uptilt_deg))
    mount[:3, :3] = [[0, sine, cosine], [-1, 0, 0], [0, -cosine, sine]]
    return mount


def camera_calibration(root: Path, uptilt_deg: float = ARDUCAM_UPTILT_DEG) -> dict:
    """One simulated Arducam input: configured uptilt, 640x360, 90-degree HFOV."""
    rig = json.loads(asset_path("dual_camera_v6/sensor_rig.json").read_text())
    intrinsics = rig["intrinsics"]
    focal = 640 * intrinsics["usd_focal_length_mm"] / intrinsics["usd_horizontal_aperture_mm"]
    return {
        "T_cam_imu": (np.linalg.inv(arducam_mount(uptilt_deg)) @ np.asarray(rig["T_body_imu"])).tolist(),
        "camera_model": "pinhole",
        "distortion_model": "radtan",
        "distortion_coeffs": [0.0] * 4,
        "intrinsics": [focal, focal, 320.0, 180.0],
        "resolution": [640, 360],
        "rostopic": "/arducam/image_raw",
        "timeshift_cam_imu": 0.0,
    }


def write_camera_calibration(root: Path, path: Path, uptilt_deg: float = ARDUCAM_UPTILT_DEG) -> dict:
    """Write flow sequences accepted by both OpenCV FileStorage and Kalibr."""
    camera = camera_calibration(root, uptilt_deg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("%YAML:1.0\ncam0:\n" + "".join(f"  {k}: {json.dumps(v)}\n" for k, v in camera.items()))
    return camera
