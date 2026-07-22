# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Generate physics-correct drone USD files across a size range.

For each drone size, exports a flattened copy of the base geometry USD with
(a) the root geometry scaled to the size and (b) the body's mass + diagonal
inertia authored to the homogeneous-scaling :class:`DroneSpec` values — so the
file is physics-correct by construction (no reliance on spawn-scale mass
behavior). Run inside the Isaac python with the bundled USD libs on the path::

    PXR=$(find env_isaaclab5 -maxdepth 8 -type d -name pxr | head -1)
    PYTHONPATH=$(dirname "$PXR"):. \
      LD_LIBRARY_PATH="$(dirname "$PXR")/bin:$LD_LIBRARY_PATH" \
      ./env_isaaclab5/bin/python assets/generate_drone_family_usd.py
"""

from __future__ import annotations

import os

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from drone_racer.assets.drone_physics import DroneSpec

_ASSETS_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_USD = os.path.join(_ASSETS_DIR, "drones", "seven_in", "7_in_drone.usd")
_OUT_DIR = os.path.join(_ASSETS_DIR, "drones", "family")
_BODY_SUBPATH = "body"  # relative to the base default prim

# Drone sizes as (name, linear scale vs the 5" base). "scale up and down".
SIZES = [
    ("three_in", 0.60),
    ("five_in", 1.00),
    ("seven_in", 1.45),
    ("nine_in", 1.86),
    ("eleven_in", 2.20),
]


def _find_body(stage: Usd.Stage) -> Usd.Prim:
    for prim in stage.Traverse():
        if prim.GetName() == _BODY_SUBPATH and prim.HasAPI(UsdPhysics.MassAPI):
            return prim
    raise RuntimeError("body prim with MassAPI not found in base USD")


def generate(name: str, scale: float) -> str:
    spec = DroneSpec.from_scale(name, scale)
    stage = Usd.Stage.Open(_BASE_USD)

    # Scale the whole articulation geometry to the target size.
    default_prim = stage.GetDefaultPrim()
    UsdGeom.XformCommonAPI(default_prim).SetScale(Gf.Vec3f(float(scale), float(scale), float(scale)))

    # Author correct physics on the body (explicit mass/inertia is NOT rescaled
    # by the geometry scale, so the plant is size-correct regardless).
    body = _find_body(stage)
    mass_api = UsdPhysics.MassAPI.Apply(body)
    mass_api.CreateMassAttr().Set(float(spec.mass))
    mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(float(spec.ixx), float(spec.iyy), float(spec.izz)))
    mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

    os.makedirs(_OUT_DIR, exist_ok=True)
    out_path = os.path.join(_OUT_DIR, f"{name}_drone.usd")
    stage.Export(out_path)  # flattened export; base file untouched
    return out_path


if __name__ == "__main__":
    for nm, sc in SIZES:
        spec = DroneSpec.from_scale(nm, sc)
        path = generate(nm, sc)
        print(
            f"wrote {os.path.relpath(path, _ASSETS_DIR)}  "
            f"scale={sc:.2f} mass={spec.mass:.3f}kg I=({spec.ixx:.4f},{spec.iyy:.4f},{spec.izz:.4f})"
        )
