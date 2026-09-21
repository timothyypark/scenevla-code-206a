"""Reference the supplied dual-camera Archer visual with Alex's physical plant."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import yaml
from pxr import Gf

from flightstack_sim.calibration import ARDUCAM_PRIM, ARDUCAM_UPTILT_DEG, FPV_PRIM
from flightstack_sim.camera_rig import configure_arducam

Usd: Any = importlib.import_module("pxr.Usd")
UsdGeom: Any = importlib.import_module("pxr.UsdGeom")
UsdPhysics: Any = importlib.import_module("pxr.UsdPhysics")
ROOT = Path(__file__).resolve().parents[1]


def build(hardware: Path, output: Path) -> None:
    raw = yaml.safe_load(hardware.read_text())
    # Alex's planner tensor rescales each axis for one equivalent arm. Restore
    # the physical rectangular tensor used by the flightstack motor plant.
    inertia = [raw["inertia"][i][i] for i in range(3)]
    inertia[0] *= 0.1413 / raw["arm_length"]
    inertia[1] *= 0.1095 / raw["arm_length"]
    source = output.parent / "dual_camera_v6/Neros_Archer_B2.usd"
    assert source.is_file(), source
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/ArcherB2")
    stage.SetDefaultPrim(root.GetPrim())
    body = stage.DefinePrim("/ArcherB2/body", "Xform")
    body.GetReferences().AddReference("dual_camera_v6/Neros_Archer_B2.usd", "/World/ArcherB2")
    mass = UsdPhysics.MassAPI.Apply(body)
    mass.CreateMassAttr(float(raw["mass"]))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1.0))
    # Keep the supplied source intact. Override the Arducam mount and its visual
    # housing together in this wrapper; the second onboard camera is FPV-only.
    configure_arducam(stage, "/ArcherB2/body")
    root.GetPrim().SetCustomData(
        {
            "sourceCredit": "User-supplied Neros Archer B2 Dual Camera v6; Alex's calibrated dynamics",
            "bodyFrame": "FLU; +X forward, +Y left, +Z up",
            "cameraCalibration": (
                f"Arducam {ARDUCAM_UPTILT_DEG:g} degree uptilt; synthetic pinhole; FPV excluded from perception"
            ),
        }
    )
    stage.GetRootLayer().Save()
    report = {
        "source": "Neros_Archer_B2_Dual_Camera_v6.zip",
        "asset_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "hardware_sha256": hashlib.sha256(hardware.read_bytes()).hexdigest(),
        "mass_kg": float(raw["mass"]),
        "inertia_kg_m2": inertia,
        "center_of_mass": [0.0, 0.0, 0.0],
        "source_camera_rig": "dual_camera_v6/sensor_rig.json",
        "perception_camera": {"sensor": "Arducam IMX477 12 MP", "prim": ARDUCAM_PRIM, "uptilt_deg": ARDUCAM_UPTILT_DEG},
        "fpv_camera": {"prim": FPV_PRIM, "perception_input": False},
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", type=Path, default=ROOT / "hardware/archer_b2.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "hardware/drones/archer_b2/archer_b2.usda")
    args = parser.parse_args()
    build(args.hardware, args.output)


if __name__ == "__main__":
    main()
