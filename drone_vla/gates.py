"""Static metric PVC layouts and conservative OpenUSD clearance checks, CPU only.

No Isaac, renderer or random sampler is invoked when reading a saved layout.
The optional generator writes explicit poses to a new YAML file.
"""

import argparse
import importlib
import json
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = ROOT / "assets/gates/pvc"
PRISM = ASSET_ROOT / "prism_gate/prism_gate.usd"
GATE_TYPE = "stacked_single_gate"
GATE_LIGHT_PATH = "/World/PVCGateLight"
DRONE_SIZE = np.array([0.422, 0.486, 0.20])
MARGINS = {
    "net_wall_margin_m": 0.15,
    "object_clearance_m": 0.10,
    "spawn_clearance_m": 0.30,
    "passage_clearance_m": 0.10,
    "approach_exit_m": 0.50,
}


def usd_modules() -> tuple[Any, Any, Any, Any]:
    usd, geometry, physics, gf = (
        importlib.import_module(f"pxr.{name}")
        for name in ("Usd", "UsdGeom", "UsdPhysics", "Gf")
    )
    return usd, geometry, physics, gf


def number(value: Any, label: str) -> float:
    assert type(value) in (int, float) and math.isfinite(value), (
        f"{label}: expected finite number"
    )
    return float(value)


def corners(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return np.array(list(product(*zip(low, high, strict=True))))


def transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return points.min(axis=0), points.max(axis=0)


def spacing(left: np.ndarray, right: np.ndarray) -> float:
    """Lower bound on solid separation from their enclosing axis-aligned boxes."""
    lo, hi = bounds(left)
    other_lo, other_hi = bounds(right)
    return float(
        np.linalg.norm(np.maximum(0, np.maximum(lo - other_hi, other_lo - hi)))
    )


@dataclass(frozen=True)
class Gate:
    id: str
    position: tuple[float, float, float]
    yaw_deg: float
    enabled: bool
    number: int = 0
    wide: bool = False

    @property
    def openings(self) -> tuple[str, str]:
        return ("left", "right") if self.wide else ("lower", "upper")

    @property
    def matrix(self) -> np.ndarray:
        c, s = (
            math.cos(math.radians(self.yaw_deg)),
            math.sin(math.radians(self.yaw_deg)),
        )
        matrix = np.eye(4)
        matrix[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        matrix[:3, 3] = self.position
        if self.wide:
            # Roll about the flight axis, center the two cubes on the saved XY,
            # and set the bottom rail on the floor using the imported asset bounds.
            roll = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
            lo, hi = bounds(
                corners(*np.asarray(inspect_prism()["local_bounds_m"])) @ roll.T
            )
            matrix[:3, 3] -= matrix[:3, :3] @ np.r_[(lo[:2] + hi[:2]) / 2, lo[2]]
            matrix[:3, :3] = matrix[:3, :3] @ roll
        return matrix

    @property
    def prim_path(self) -> str:
        return f"/World/PVCGates/{self.id}"


@dataclass(frozen=True)
class Layout:
    path: Path
    data: dict[str, Any]
    digest: str
    gates: tuple[Gate, ...]

    @property
    def prism(self) -> bool:
        return self.data["schema"] == "prism_gate_layout_v1"

    def inspect(self) -> dict:
        return inspect_prism() if self.prism else inspect_asset()

    @classmethod
    def read(cls, path: Path) -> "Layout":
        raw = path.read_bytes()
        return cls.parse(path, yaml.safe_load(raw), sha256(raw).hexdigest())

    @classmethod
    def parse(cls, path: Path, data: dict[str, Any], digest: str) -> "Layout":
        assert isinstance(data, dict), f"{path}: layout must be a mapping"
        required = {"schema", "scene_id", "asset_root", "gates", *MARGINS}
        assert required <= set(data), (
            f"{path}: missing fields {sorted(required - set(data))}"
        )
        assert set(data) <= {
            "schema",
            "scene_id",
            "asset_root",
            "gates",
            "generation",
            *MARGINS,
        }, (
            f"{path}: unknown layout field (scale/reconstruction transforms are forbidden)"
        )
        prism = data["schema"] == "prism_gate_layout_v1"
        assert (data["schema"], data["scene_id"]) in {
            ("pvc_gate_layout_v2", "nighttime_net"),
            ("prism_gate_layout_v1", "warehouse_night_2"),
        }, (
            f"{path}: use pvc_gate_layout_v2 for nighttime_net or prism_gate_layout_v1 for warehouse_night_2"
        )
        assert isinstance(data["asset_root"], str)
        assert (path.parent / data["asset_root"]).resolve() == ASSET_ROOT.resolve(), (
            f"{path}: asset_root must resolve to repository-owned {ASSET_ROOT}"
        )
        for key in MARGINS:
            assert number(data[key], f"{path}: {key}") >= 0, f"{path}: negative {key}"
        assert isinstance(data["gates"], list), f"{path}: gates must be a list"
        gate_type = "prism_gate" if prism else GATE_TYPE
        gates = []
        for item in data["gates"]:
            assert isinstance(item, dict) and set(item) == {
                *(["orientation"] if prism else []),
                "id",
                "number",
                "type",
                "position_m",
                "yaw_deg",
                "enabled",
            }, (
                f"{path}: each gate needs only id/number/type/position_m/yaw_deg/enabled; no scale"
            )
            assert type(item["number"]) is int and item["number"] > 0
            identity = item["id"]
            assert isinstance(identity, str) and re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_]*", identity
            ), f"{path}: invalid gate id {identity!r}"
            assert item["type"] == gate_type, (
                f"{identity}: only {gate_type} is supported by this layout"
            )
            assert type(item["enabled"]) is bool, f"{identity}: enabled must be boolean"
            position = item["position_m"]
            assert isinstance(position, list) and len(position) == 3, (
                f"{identity}: position_m needs XYZ"
            )
            x, y, z = [number(v, identity) for v in position]
            assert z == 0, (
                f"{identity}: this layout supports floor-standing gates only (z=0)"
            )
            yaw = (number(item["yaw_deg"], identity) + 180) % 360 - 180
            if prism:
                assert item["orientation"] in {"tall", "wide"}
            gates.append(
                Gate(
                    identity,
                    (x, y, z),
                    yaw,
                    item["enabled"],
                    item["number"],
                    item.get("orientation") == "wide",
                )
            )
        assert len({gate.id for gate in gates}) == len(gates), (
            f"{path}: duplicate gate id"
        )
        assert len({gate.number for gate in gates}) == len(gates), (
            "duplicate gate number"
        )
        return cls(path.resolve(), data, digest, tuple(gates))

    def compose(self, stage: Any, debug: bool = False) -> None:
        usd, geometry, physics, gf = usd_modules()
        for gate in self.gates:
            if not gate.enabled:
                continue
            placement = geometry.Xform.Define(stage, gate.prim_path)
            placement.GetPrim().GetReferences().AddReference(
                str(PRISM if self.prism else asset_path())
            )
            placement.MakeMatrixXform().Set(gf.Matrix4d(gate.matrix.T.tolist()))
            apply_pvc_materials(stage, gate)
            if debug:
                for prim in usd.PrimRange(placement.GetPrim()):
                    if prim.HasAPI(physics.CollisionAPI):
                        imageable = geometry.Imageable(prim)
                        imageable.MakeVisible()
                        imageable.CreatePurposeAttr(geometry.Tokens.default_)
        targets = [gate.prim_path for gate in self.gates if gate.enabled]
        if targets:
            lighting: Any = importlib.import_module("pxr.UsdLux")
            sdf: Any = importlib.import_module("pxr.Sdf")
            geometry.Xform.Define(stage, GATE_LIGHT_PATH)
            fill = lighting.DomeLight.Define(stage, GATE_LIGHT_PATH + "/Fill")
            fill.CreateIntensityAttr(850.0)
            lights = [(fill, targets)]
            for gate in self.gates:
                if not gate.enabled:
                    continue
                key = lighting.RectLight.Define(stage, GATE_LIGHT_PATH + "/" + gate.id)
                key.CreateIntensityAttr(8000.0)
                key.CreateWidthAttr(1.5)
                key.CreateHeightAttr(1.5)
                # A ceiling panel aimed down (-Z). All gates share the same
                # world-space lighting direction, with isolated shadow casters.
                geometry.Xformable(key).MakeMatrixXform().Set(
                    gf.Matrix4d().SetTranslate(
                        gf.Vec3d(gate.position[0] + 0.8, gate.position[1] - 0.8, 3.15)
                    )
                )
                lights.append((key, [gate.prim_path]))
            for light, paths in lights:
                lighting.ShadowAPI.Apply(light.GetPrim()).CreateShadowEnableAttr(
                    light != fill
                )
                light.CreateColorAttr(gf.Vec3f(1.0, 0.99, 0.97))
                light.GetPrim().CreateAttribute(
                    "visibleInPrimaryRay", sdf.ValueTypeNames.Bool
                ).Set(False)
                api = lighting.LightAPI(light.GetPrim())
                for collection in (
                    api.GetLightLinkCollectionAPI(),
                    api.GetShadowLinkCollectionAPI(),
                ):
                    collection.CreateIncludeRootAttr(False)
                    collection.CreateExpansionRuleAttr(usd.Tokens.expandPrims)
                    collection.CreateIncludesRel().SetTargets(paths)


def apply_pvc_materials(stage: Any, gate: Gate) -> None:
    """Scene-layer PVC finishes; the team-authored asset stays byte-identical."""
    _, _, _, gf = usd_modules()
    shade: Any = importlib.import_module("pxr.UsdShade")
    sdf: Any = importlib.import_module("pxr.Sdf")
    for name, color, roughness in (
        ("WhitePVC", (0.86, 0.865, 0.84), 0.45),
        ("ConnectorPVC", (0.80, 0.805, 0.78), 0.58),
    ):
        material = shade.Material.Define(stage, gate.prim_path + "/Looks/" + name)
        shader = shade.Shader.Define(stage, str(material.GetPath()) + "/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", sdf.ValueTypeNames.Color3f).Set(
            gf.Vec3f(*color)
        )
        shader.CreateInput("roughness", sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("ior", sdf.ValueTypeNames.Float).Set(1.54)
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        if name == "ConnectorPVC":
            shade.MaterialBindingAPI.Apply(
                stage.GetPrimAtPath(gate.prim_path + "/Visuals/Connectors")
            ).Bind(material, bindingStrength=shade.Tokens.strongerThanDescendants)


def asset_path() -> Path:
    return ASSET_ROOT / GATE_TYPE / f"{GATE_TYPE}.usd"


def solid_points(prim: Any) -> np.ndarray:
    """Mesh vertices or a conservative cylinder box in world coordinates."""
    usd, geometry, _, _ = usd_modules()
    if prim.IsA(geometry.Mesh):
        points = np.asarray(geometry.Mesh(prim).GetPointsAttr().Get(), dtype=float)
    else:
        assert prim.IsA(geometry.Cylinder), (
            f"Unsupported gate collider: {prim.GetPath()}"
        )
        cylinder = geometry.Cylinder(prim)
        half = np.full(3, float(cylinder.GetRadiusAttr().Get()))
        half["XYZ".index(str(cylinder.GetAxisAttr().Get()))] = (
            float(cylinder.GetHeightAttr().Get()) / 2
        )
        points = corners(-half, half)
    matrix = np.asarray(
        geometry.Xformable(prim).ComputeLocalToWorldTransform(usd.TimeCode.Default())
    ).T
    return transform(points, matrix)


def colliders(root: Any) -> dict[str, np.ndarray]:
    usd, _, physics, _ = usd_modules()
    return {
        str(prim.GetPath()): solid_points(prim)
        for prim in usd.PrimRange(root)
        if prim.HasAPI(physics.CollisionAPI)
        and physics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
    }


@lru_cache
def inspect_prism() -> dict:
    usd, geometry, physics, _ = usd_modules()
    stage = usd.Stage.Open(str(PRISM))
    root = stage.GetDefaultPrim()
    assert root.GetAttribute("gate:model").Get() == "prism_gate"
    assert (
        geometry.GetStageUpAxis(stage) == "Z"
        and geometry.GetStageMetersPerUnit(stage) == 1
    )
    solids = colliders(root)
    assert len(solids) == root.GetAttribute("gate:partCount").Get() == 32
    assert not any(p.HasAPI(physics.RigidBodyAPI) for p in usd.PrimRange(root))
    low, high = bounds(np.vstack(list(solids.values())))
    assert np.allclose(
        [low, high],
        [
            root.GetAttribute("gate:expectedMinMeters").Get(),
            root.GetAttribute("gate:expectedMaxMeters").Get(),
        ],
        atol=2e-5,
    )
    return {
        "sha256": sha256(PRISM.read_bytes()).hexdigest(),
        "local_bounds_m": [low.tolist(), high.tolist()],
        "flight_corridor_mins": np.array(
            root.GetAttribute("gate:flightCorridorMins").Get()
        ).tolist(),
        "flight_corridor_maxs": np.array(
            root.GetAttribute("gate:flightCorridorMaxs").Get()
        ).tolist(),
        "static_colliders": len(solids),
    }


def inspect_asset() -> dict[str, Any]:
    usd, geometry, physics, _ = usd_modules()
    shade: Any = importlib.import_module("pxr.UsdShade")
    utils: Any = importlib.import_module("pxr.UsdUtils")
    path = asset_path()
    source = json.loads((ASSET_ROOT / "SOURCE.json").read_text())
    expected = source["assets"][GATE_TYPE]
    assert (
        path.stat().st_size == expected["bytes"]
        and sha256(path.read_bytes()).hexdigest() == expected["sha256"]
    ), f"{path}: source checksum mismatch or unresolved Git LFS pointer"
    stage = usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    assert (
        str(root.GetPath()) == "/Gate"
        and not geometry.Xformable(root).GetOrderedXformOps()
    )
    assert (
        geometry.GetStageMetersPerUnit(stage) == 1
        and geometry.GetStageUpAxis(stage) == "Z"
    )
    nodes = list(usd.PrimRange(root))
    assert not any(p.HasAPI(physics.RigidBodyAPI) for p in nodes), (
        "Gates must remain static"
    )
    solids = colliders(root)
    assert len(solids) == expected["colliders"] == 21
    assert (
        sum(p.IsA(geometry.Cylinder) for p in nodes if p.HasAPI(physics.CollisionAPI))
        == 15
    )
    visuals = [
        p
        for p in nodes
        if str(p.GetPath()).startswith("/Gate/Visuals/") and p.IsA(geometry.Mesh)
    ]
    assert len(visuals) == 21
    for prim in visuals:
        assert not prim.HasAPI(physics.CollisionAPI), (
            f"Visual collider duplicates: {prim.GetPath()}"
        )
        material, _ = shade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        assert str(material.GetPath()) == "/Gate/Looks/WhitePVC"
    for prim in nodes:
        if prim.HasAPI(physics.CollisionAPI):
            assert str(prim.GetPath()).startswith("/Gate/Collisions/")
            assert (
                geometry.Imageable(prim).ComputeVisibility()
                == geometry.Tokens.invisible
            )
            assert geometry.Imageable(prim).ComputePurpose() == geometry.Tokens.guide
            if prim.IsA(geometry.Mesh):
                assert (
                    physics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
                    == physics.Tokens.convexHull
                )
            assert math.isclose(
                prim.GetAttribute("physxCollision:contactOffset").Get(),
                0.001,
                abs_tol=1e-7,
            )
            assert prim.GetAttribute("physxCollision:restOffset").Get() == 0
    low, high = bounds(np.concatenate([solid_points(p) for p in visuals]))
    assert np.allclose(high - low, expected["dimensions_m"], atol=2e-5)
    assert np.allclose(
        low, root.GetAttribute("gate:expectedMinMeters").Get(), atol=2e-5
    )
    assert np.allclose(
        high, root.GetAttribute("gate:expectedMaxMeters").Get(), atol=2e-5
    )
    layers, dependencies, unresolved = utils.ComputeAllDependencies(str(path))
    assert len(layers) == 1 and not dependencies and not unresolved, (
        f"{path}: not self-contained"
    )
    lows = np.asarray(root.GetAttribute("gate:flightCorridorMins").Get())
    highs = np.asarray(root.GetAttribute("gate:flightCorridorMaxs").Get())
    assert lows.shape == highs.shape == (2, 3)
    return {
        "source": source,
        "source_manifest_sha256": sha256(
            (ASSET_ROOT / "SOURCE.json").read_bytes()
        ).hexdigest(),
        "asset_sha256": expected["sha256"],
        "local_bounds_m": [low.tolist(), high.tolist()],
        "flight_corridor_mins": lows.tolist(),
        "flight_corridor_maxs": highs.tolist(),
        "frame_planes_y": list(root.GetAttribute("gate:framePlanesY").Get()),
        "static_colliders": len(solids),
    }


def validate_stage(
    stage: Any, settings: dict[str, Any], layout: Layout, asset: dict[str, Any]
) -> dict[str, Any]:
    """Conservative certificates from composed geometry; no PhysX claim."""
    usd, geometry, physics, _ = usd_modules()
    assert settings["scene_id"] == layout.data["scene_id"]
    margin = layout.data
    size = np.array(settings["net_dimensions_m"])
    lower = np.array(
        [
            -size[0] / 2 + margin["net_wall_margin_m"],
            -size[1] / 2 + margin["net_wall_margin_m"],
            0,
        ]
    )
    upper = np.array(
        [
            size[0] / 2 - margin["net_wall_margin_m"],
            size[1] / 2 - margin["net_wall_margin_m"],
            size[2] - margin["net_wall_margin_m"],
        ]
    )
    active = [g for g in layout.gates if g.enabled]
    solids = {g.id: colliders(stage.GetPrimAtPath(g.prim_path)) for g in active}
    objects = colliders(stage.GetPrimAtPath("/World/Objects"))
    spawn_gate = Gate(
        "spawn",
        tuple(settings["spawn_position_m"]),
        math.degrees(settings["spawn_yaw_rad"]),
        True,
    )
    spawn = transform(corners(-DRONE_SIZE / 2, DRONE_SIZE / 2), spawn_gate.matrix)
    records = []
    for gate in active:
        prim = stage.GetPrimAtPath(gate.prim_path)
        assert len(solids[gate.id]) == asset["static_colliders"], (
            f"{gate.id}: missing source colliders"
        )
        assert not any(p.HasAPI(physics.RigidBodyAPI) for p in usd.PrimRange(prim)), (
            f"{gate.id}: dynamic gate"
        )
        actual = np.asarray(
            geometry.Xformable(prim).ComputeLocalToWorldTransform(
                usd.TimeCode.Default()
            )
        ).T
        assert np.allclose(actual, gate.matrix, atol=1e-8), (
            f"{gate.id}: world transform differs"
        )
        cache = geometry.BBoxCache(
            usd.TimeCode.Default(),
            [geometry.Tokens.default_, geometry.Tokens.render, geometry.Tokens.guide],
        )
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        expected = bounds(
            transform(corners(*np.asarray(asset["local_bounds_m"])), gate.matrix)
        )
        assert np.allclose([box.GetMin(), box.GetMax()], expected, atol=2e-5), (
            f"{gate.id}: referenced bounds differ"
        )
        lo, hi = expected
        assert np.all(lo >= lower - 2e-5) and np.all(hi <= upper + 2e-5), (
            f"{gate.id} ({gate.prim_path}): outside net/margins; bounds {[lo.tolist(), hi.tolist()]}"
        )
        obstacles = {
            **objects,
            **{
                p: v
                for identity, group in solids.items()
                if identity != gate.id
                for p, v in group.items()
            },
        }
        measured = {}
        for obstacle, points in {**obstacles, "spawn": spawn}.items():
            gap = min(spacing(part, points) for part in solids[gate.id].values())
            required = (
                margin["spawn_clearance_m"]
                if obstacle == "spawn"
                else margin["object_clearance_m"]
            )
            assert gap > 1e-7 and gap + 1e-7 >= required, (
                f"{gate.id} ({gate.prim_path}): {obstacle} conservative clearance {gap:.4f} m < {required:.4f} m or overlapping bounds"
            )
            measured[obstacle] = gap
        inverse = np.linalg.inv(gate.matrix)
        passages = []
        for level, (clo, chi) in enumerate(
            zip(
                asset["flight_corridor_mins"],
                asset["flight_corridor_maxs"],
                strict=True,
            )
        ):
            clo, chi = np.asarray(clo), np.asarray(chi)
            center = (clo + chi) / 2
            # Body +X follows gate +Y; local gate X therefore contains body width.
            half = DRONE_SIZE[[1, 0, 2]] / 2 + margin["passage_clearance_m"]
            if gate.wide:
                half = half[[2, 1, 0]]
            assert np.all(2 * half[[0, 2]] < (chi - clo)[[0, 2]]), (
                f"{gate.id}: Archer does not fit opening {level}"
            )
            start, end = center.copy(), center.copy()
            start[1], end[1] = (
                clo[1] - margin["approach_exit_m"],
                chi[1] + margin["approach_exit_m"],
            )
            sweep = corners(start - half, end + half)
            world = transform(sweep, gate.matrix)
            low, high = bounds(world)
            assert np.all(low >= lower) and np.all(high <= upper), (
                f"{gate.id}: opening {level} approach/exit envelope outside net"
            )
            for obstacle, points in {**obstacles, **solids[gate.id]}.items():
                assert spacing(sweep, transform(points, inverse)) > 1e-7, (
                    f"{gate.id}: opening {level} full-Archer passage blocked by {obstacle} (conservative bounds)"
                )
            passages.append(
                {
                    "level": level,
                    "center_world_m": transform(center[None], gate.matrix)[0].tolist(),
                    "swept_envelope_world_corners_m": world.tolist(),
                }
            )
        records.append(
            {
                "id": gate.id,
                "number": gate.number,
                "type": "prism_gate" if layout.prism else GATE_TYPE,
                "prim_path": gate.prim_path,
                "position_m": list(gate.position),
                "yaw_deg": gate.yaw_deg,
                "world_from_gate": gate.matrix.tolist(),
                "world_bounds_m": [lo.tolist(), hi.tolist()],
                "clearance_lower_bounds_m": measured,
                "passages": passages,
                "materials": {
                    name: {
                        "diffuse_color": list(
                            stage.GetPrimAtPath(
                                gate.prim_path + "/Looks/" + name + "/PreviewSurface"
                            )
                            .GetAttribute("inputs:diffuseColor")
                            .Get()
                        ),
                        "roughness": stage.GetPrimAtPath(
                            gate.prim_path + "/Looks/" + name + "/PreviewSurface"
                        )
                        .GetAttribute("inputs:roughness")
                        .Get(),
                    }
                    for name in ("WhitePVC", "ConnectorPVC")
                },
            }
        )
    light_root = stage.GetPrimAtPath(GATE_LIGHT_PATH)
    lighting = (
        [
            {
                "prim_path": str(light.GetPath()),
                "type": light.GetTypeName(),
                "intensity": light.GetAttribute("inputs:intensity").Get(),
                "color": list(light.GetAttribute("inputs:color").Get()),
                "shadows_enabled": light.GetAttribute("inputs:shadow:enable").Get(),
                "width_m": light.GetAttribute("inputs:width").Get(),
                "height_m": light.GetAttribute("inputs:height").Get(),
                "world_from_light": np.asarray(
                    geometry.Xformable(light).ComputeLocalToWorldTransform(
                        usd.TimeCode.Default()
                    )
                ).T.tolist(),
                "visible_in_primary_ray": light.GetAttribute(
                    "visibleInPrimaryRay"
                ).Get(),
                "illuminated_paths": [
                    str(path)
                    for path in light.GetRelationship(
                        "collection:lightLink:includes"
                    ).GetTargets()
                ],
                "shadow_casting_paths": [
                    str(path)
                    for path in light.GetRelationship(
                        "collection:shadowLink:includes"
                    ).GetTargets()
                ],
            }
            for light in light_root.GetChildren()
        ]
        if light_root
        else []
    )
    return {
        "schema": "pvc_gate_layout_evidence_v1",
        "layout_sha256": layout.digest,
        "layout": layout.data,
        "asset": asset,
        "instances": records,
        "lighting": lighting,
        "scope": "Conservative enclosing-box geometry checks; level, passage-aligned Archer; not PhysX or pilot validation",
        "isaac_runtime_verified": False,
        "net_alignment": settings["alignment"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "generate"))
    parser.add_argument(
        "--scene", type=Path, default=ROOT / "configs/vla/nighttime_net.json"
    )
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    from drone_vla.scene import Scene

    usd, _, _, _ = usd_modules()
    scene = Scene.read(args.scene)
    stage = usd.Stage.CreateInMemory()
    scene.compose_geometry(stage)
    if args.mode == "generate":
        asset = inspect_asset()
        assert args.count >= 0 and not args.layout.exists(), (
            "Use a nonnegative count and a NEW layout filename"
        )
        data = {
            "schema": "pvc_gate_layout_v2",
            "scene_id": scene.settings["scene_id"],
            "asset_root": os.path.relpath(ASSET_ROOT, args.layout.resolve().parent),
            **MARGINS,
            "generation": {
                "seed": args.seed,
                "requested_count": args.count,
                "method": "bounded rejection sampling, saved explicit poses; never sampled at launch/reset",
            },
            "gates": [],
        }
        rng = np.random.default_rng(args.seed)
        size = np.array(scene.settings["net_dimensions_m"])
        failure = ""
        for _ in range(max(1, args.count * 1000)):
            if len(data["gates"]) == args.count:
                break
            identity = f"stacked_{len(data['gates']) + 1:02d}"
            data["gates"].append(
                {
                    "id": identity,
                    "number": len(data["gates"]) + 1,
                    "type": GATE_TYPE,
                    "position_m": [
                        round(float(rng.uniform(-size[0] / 2, size[0] / 2)), 4),
                        round(float(rng.uniform(-size[1] / 2, size[1] / 2)), 4),
                        0.0,
                    ],
                    "yaw_deg": round(float(rng.uniform(-180, 180)), 2),
                    "enabled": True,
                }
            )
            candidate = Layout.parse(args.layout, data, "not_saved")
            candidate.compose(stage)
            try:
                validate_stage(stage, scene.settings, candidate, asset)
            except AssertionError as exc:
                failure = str(exc)
                data["gates"].pop()
                stage.RemovePrim(f"/World/PVCGates/{identity}")
        assert len(data["gates"]) == args.count, (
            f"No feasible layout found within sampling budget; found {len(data['gates'])}/{args.count}; last rejection: {failure}. No file written; reduce count or change seed."
        )
        args.layout.parent.mkdir(parents=True, exist_ok=True)
        with args.layout.open("x") as output:
            yaml.safe_dump(data, output, sort_keys=False)
    layout = Layout.read(args.layout)
    layout.compose(stage)
    report = validate_stage(stage, scene.settings, layout, layout.inspect())
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "layout": str(args.layout),
                "enabled_gates": len(report["instances"]),
                "geometry_valid": True,
                "isaac_runtime_verified": False,
            }
        )
    )


if __name__ == "__main__":
    main()
