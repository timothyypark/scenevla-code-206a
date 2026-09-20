"""The referenced dual-camera USD and the estimator exports must agree."""

from pathlib import Path

import numpy as np
import pytest
from flightstack_sim.assets import asset_path
from flightstack_sim.calibration import camera_calibration


def test_supplied_usd_primary_camera_matches_vio_and_pnp() -> None:
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(asset_path("archer_b2.usda")))
    body = stage.GetPrimAtPath("/ArcherB2/body")
    assert [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)] == [body]
    assert UsdPhysics.MassAPI(body).GetMassAttr().Get() == pytest.approx(1.625)
    cameras = [p for p in stage.Traverse() if p.GetTypeName() == "Camera"]
    assert len(cameras) == 2
    primary = stage.GetPrimAtPath("/ArcherB2/body/Sensors/IMU/CameraOptical/PrimaryCamera")
    world_from_usd = np.asarray(UsdGeom.Xformable(primary).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    world_from_optical = world_from_usd @ np.diag([1, -1, -1, 1])
    exported = camera_calibration(Path.cwd())
    np.testing.assert_allclose(np.linalg.inv(world_from_optical), exported["T_cam_imu"], atol=1e-8)
    np.testing.assert_allclose(world_from_optical[:3, 3], [0.093, -0.014, -0.015])
    assert exported["intrinsics"] == [320.0, 320.0, 320.0, 180.0]
