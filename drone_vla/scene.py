"""Compose immutable splats, metric net walls, and rigid decoration proxies."""

import importlib
import json
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from drone_vla.gates import DRONE_SIZE, Layout, inspect_asset, validate_stage


@dataclass(frozen=True)
class Scene:
    path: Path
    settings: dict[str, Any]
    assets: Path
    gates: Layout | None = None
    gate_report: dict[str, Any] = field(default_factory=dict)

    @property
    def composite(self) -> Path:
        return (self.path.parent / self.settings["composite_asset"]).resolve()

    @classmethod
    def read(cls, path: Path, gate_layout: Path | None = None) -> "Scene":
        path = path.resolve()
        settings = json.loads(path.read_text())
        assets = (path.parent / settings["asset_directory"]).resolve()
        matrix = np.asarray(settings["world_from_splat"])
        assert matrix.shape == (4, 4) and np.isfinite(matrix).all()
        assert np.allclose(matrix[3], [0, 0, 0, 1])
        gram = matrix[:3, :3].T @ matrix[:3, :3]
        assert (
            np.allclose(gram, np.eye(3) * gram[0, 0])
            and np.linalg.det(matrix[:3, :3]) > 0
        )
        for name in ("nighttime_walk", *(obj["name"] for obj in settings["objects"])):
            assert (assets / f"{name}_sim.usd").is_file(), name
        return cls(
            path, settings, assets, Layout.read(gate_layout) if gate_layout else None
        )

    def outside_net(self, position: np.ndarray, rotation: np.ndarray) -> bool:
        """Entire rotated Archer collision envelope must remain inside the net."""
        half = np.abs(rotation) @ (DRONE_SIZE / 2)
        size = np.asarray(self.settings["net_dimensions_m"])
        lower = np.array([-size[0] / 2, -size[1] / 2, 0])
        upper = np.array([size[0] / 2, size[1] / 2, size[2]])
        return bool(
            np.any(position - half <= lower) or np.any(position + half >= upper)
        )

    def compose(self, debug: bool = False) -> None:
        import carb.settings
        import omni.usd
        from pxr import Usd

        context: Any = omni.usd.get_context()
        stage = context.get_stage()
        source = Usd.Stage.Open(str(self.assets / "nighttime_walk_sim.usd"))
        render = source.GetRootLayer().customLayerData["renderSettings"]
        stage.GetRootLayer().customLayerData = {"renderSettings": render}
        for key, value in render.items():
            carb.settings.get_settings().set("/" + key.replace(":", "/"), value)
        self.compose_geometry(stage, debug)

    def compose_geometry(self, stage: Any, debug: bool = False) -> None:
        """Shared CPU/OpenUSD and Isaac composition; no renderer initialization."""
        from pxr import Gf, Usd, UsdGeom

        physics: Any = importlib.import_module("pxr.UsdPhysics")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, "Z")
        environment = UsdGeom.Xform.Define(stage, "/World/Environment")
        manifest = json.loads(self.composite.with_suffix(".json").read_text())
        assert (
            manifest["scene_config_sha256"]
            == sha256(self.path.read_bytes()).hexdigest()
        ), (
            "Rebuild the composite with scripts/prepare_vla.sh after editing scene geometry"
        )
        environment.GetPrim().GetReferences().AddReference(str(self.composite))
        for obj in self.settings["objects"]:
            name = obj["name"]
            placement = UsdGeom.Xform.Define(stage, f"/World/Objects/{name}")
            matrix = np.asarray(manifest["objects"][name]["world_from_asset"])
            placement.AddTransformOp().Set(Gf.Matrix4d(*matrix.T.reshape(-1).tolist()))
            asset = UsdGeom.Xform.Define(stage, f"{placement.GetPath()}/Asset")
            asset.GetPrim().GetReferences().AddReference(
                str(self.assets / f"{name}_sim.usd")
            )
            stage.GetPrimAtPath(
                f"{asset.GetPath()}/ReconstructedAsset/GaussianVisuals"
            ).SetActive(False)
            if debug:
                for prim in Usd.PrimRange(asset.GetPrim()):
                    if prim.HasAPI(physics.CollisionAPI):
                        UsdGeom.Imageable(prim).MakeVisible()
        length, width, height = self.settings["net_dimensions_m"]
        thickness = 0.08
        walls = [
            ("Floor", (0, 0, -thickness / 2), (length, width, thickness)),
            ("Ceiling", (0, 0, height + thickness / 2), (length, width, thickness)),
            (
                "East",
                ((length + thickness) / 2, 0, height / 2),
                (thickness, width, height),
            ),
            (
                "West",
                (-(length + thickness) / 2, 0, height / 2),
                (thickness, width, height),
            ),
            (
                "North",
                (0, (width + thickness) / 2, height / 2),
                (length, thickness, height),
            ),
            (
                "South",
                (0, -(width + thickness) / 2, height / 2),
                (length, thickness, height),
            ),
        ]
        for name, center, size in walls:
            cube = UsdGeom.Cube.Define(stage, f"/World/Net/{name}")
            cube.CreateSizeAttr(1)
            cube.AddTranslateOp().Set(Gf.Vec3d(*center))
            cube.AddScaleOp().Set(Gf.Vec3d(*size))
            cube.CreateDisplayColorAttr([(0.2, 0.6, 0.9)])
            if not debug:
                cube.MakeInvisible()
            physics.CollisionAPI.Apply(cube.GetPrim())
        if self.gates is not None:
            asset = inspect_asset()
            self.gates.compose(stage, debug)
            self.gate_report.clear()
            self.gate_report.update(
                validate_stage(stage, self.settings, self.gates, asset)
            )
