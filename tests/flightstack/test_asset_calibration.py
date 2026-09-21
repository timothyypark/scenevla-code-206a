"""The referenced dual-camera USD and the estimator exports must agree."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from flightstack_sim.assets import asset_path
from flightstack_sim.calibration import ARDUCAM_PRIM, FPV_PRIM, camera_calibration
from flightstack_sim.camera_rig import configure_arducam


@pytest.mark.parametrize("uptilt", [0.0, 10.0, 25.0])
def test_supplied_usd_primary_camera_matches_vio_and_pnp(uptilt: float) -> None:
    # The Kit-generated stubs incorrectly type several USD factories as None.
    Usd: Any = pytest.importorskip("pxr.Usd")
    UsdGeom: Any = pytest.importorskip("pxr.UsdGeom")
    UsdPhysics: Any = pytest.importorskip("pxr.UsdPhysics")

    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/ArcherB2").GetReferences().AddReference(str(asset_path("archer_b2.usda")))
    body = stage.GetPrimAtPath("/ArcherB2/body")
    assert [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)] == [body]
    assert UsdPhysics.MassAPI(body).GetMassAttr().Get() == pytest.approx(1.625)
    cameras = [p for p in stage.Traverse() if p.GetTypeName() == "Camera"]
    assert len(cameras) == 2
    primary = stage.GetPrimAtPath(f"/ArcherB2/body/{ARDUCAM_PRIM}")
    fpv = stage.GetPrimAtPath(f"/ArcherB2/body/{FPV_PRIM}")
    fpv_pose = UsdGeom.Xformable(fpv).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    default_pose = np.asarray(UsdGeom.Xformable(primary).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    np.testing.assert_allclose(
        np.linalg.inv(default_pose @ np.diag([1, -1, -1, 1])), camera_calibration(Path.cwd())["T_cam_imu"], atol=1e-8
    )
    # Applying a runtime world override twice must not accumulate visual tilt.
    configure_arducam(stage, "/ArcherB2/body", uptilt)
    configure_arducam(stage, "/ArcherB2/body", uptilt)
    world_from_usd = np.asarray(UsdGeom.Xformable(primary).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    world_from_optical = world_from_usd @ np.diag([1, -1, -1, 1])
    exported = camera_calibration(Path.cwd(), uptilt)
    np.testing.assert_allclose(np.linalg.inv(world_from_optical), exported["T_cam_imu"], atol=1e-8)
    np.testing.assert_allclose(world_from_optical[:3, 3], [0.093, -0.014, -0.015])
    assert exported["intrinsics"] == [320.0, 320.0, 320.0, 180.0]
    assert np.degrees(np.arcsin(world_from_optical[2, 2])) == pytest.approx(uptilt)
    assert UsdGeom.Xformable(fpv).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) == fpv_pose
    assert primary.GetCustomDataByKey("role") == "perception"
    assert fpv.GetCustomDataByKey("role") == "fpv"
    glass = stage.GetPrimAtPath("/ArcherB2/body/Visuals/Camera_primary_optical_glass")
    glass_pose = np.asarray(UsdGeom.Xformable(glass).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    np.testing.assert_allclose(glass_pose[:3, 2], world_from_optical[:3, 2], atol=1e-6)
