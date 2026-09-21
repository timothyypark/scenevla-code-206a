"""Apply the configured Arducam pose to USD optics and housing together."""

import importlib
from pathlib import PurePosixPath
from typing import Any

import numpy as np

from flightstack_sim.calibration import ARDUCAM_PRIM, ARDUCAM_UPTILT_DEG, FPV_PRIM, arducam_mount


def configure_arducam(stage: Any, body_path: str, uptilt_deg: float = ARDUCAM_UPTILT_DEG) -> None:
    """Author layer overrides only; leave the source asset and FPV pose intact."""
    gf: Any = importlib.import_module("pxr.Gf")
    geometry: Any = importlib.import_module("pxr.UsdGeom")
    optical = geometry.Xformable(stage.GetPrimAtPath(f"{body_path}/{PurePosixPath(ARDUCAM_PRIM).parent}"))
    imu = geometry.Xformable(stage.GetPrimAtPath(f"{body_path}/Sensors/IMU"))
    body_from_imu = np.asarray(imu.GetLocalTransformation()).T
    original = body_from_imu @ np.asarray(optical.GetLocalTransformation()).T
    mount = arducam_mount(uptilt_deg)
    optical.MakeMatrixXform().Set(gf.Matrix4d((np.linalg.inv(body_from_imu) @ mount).T.tolist()))
    delta = mount @ np.linalg.inv(original)
    for prim in stage.GetPrimAtPath(f"{body_path}/Visuals").GetChildren():
        if prim.GetName().startswith("Camera_primary_"):
            xform = geometry.Xformable(prim)
            pose = np.asarray(xform.GetLocalTransformation()).T
            xform.MakeMatrixXform().Set(gf.Matrix4d((delta @ pose).T.tolist()))
    stage.GetPrimAtPath(f"{body_path}/{ARDUCAM_PRIM}").SetCustomData(
        {"role": "perception", "sensor": "Arducam IMX477 12 MP", "rosTopic": "/arducam/image_raw"}
    )
    stage.GetPrimAtPath(f"{body_path}/{FPV_PRIM}").SetCustomData({"role": "fpv"})
