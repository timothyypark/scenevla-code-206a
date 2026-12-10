"""Actual USD assets, composed scene, YAML and recording integration; no Kit/GPU."""

import copy
import json
import os
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import yaml

from drone_vla.gates import (
    ASSET_ROOT,
    DRONE_SIZE,
    GATE_LIGHT_PATH,
    Layout,
    asset_path,
    colliders,
    inspect_asset,
    transform,
    usd_modules,
    validate_stage,
)
from drone_vla.recording import Episode
from drone_vla.scene import Scene

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "configs/vla/nighttime_net.json"
PRACTICE = ROOT / "configs/vla/gate_layouts/nighttime_pvc_practice.yaml"


@pytest.fixture
def layout_file(tmp_path: Path) -> Path:
    data = yaml.safe_load(PRACTICE.read_text())
    data["asset_root"] = str(ASSET_ROOT)
    path = tmp_path / "layout.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_source_and_relocated_asset_are_self_contained(tmp_path: Path) -> None:
    from pxr import UsdShade, UsdUtils

    usd, geometry, physics, _ = usd_modules()
    report = inspect_asset()
    assert report["static_colliders"] == 21
    assert len(report["flight_corridor_mins"]) == 2
    relocated = tmp_path / "gate.usd"
    shutil.copyfile(asset_path(), relocated)
    stage = usd.Stage.Open(str(relocated))
    assert len(colliders(stage.GetDefaultPrim())) == 21
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(relocated))
    assert len(layers) == 1 and not assets and not unresolved
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith("/Gate/Visuals/") and prim.IsA(geometry.Mesh):
            assert not prim.HasAPI(physics.CollisionAPI)
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            assert str(material.GetPath()) == "/Gate/Looks/WhitePVC"


def test_two_gate_composition_and_recording_provenance(tmp_path: Path) -> None:
    from pxr import UsdLux, UsdShade

    usd, geometry, physics, _ = usd_modules()
    scene_hash = sha256(SCENE.read_bytes()).hexdigest()
    source_hash = sha256(asset_path().read_bytes()).hexdigest()
    scene = Scene.read(SCENE, PRACTICE)
    stage = usd.Stage.CreateInMemory()
    scene.compose_geometry(stage)
    report = scene.gate_report
    assert scene.gates is not None
    lights = stage.GetPrimAtPath(GATE_LIGHT_PATH).GetChildren()
    assert len(lights) == 3
    for light in lights:
        api = UsdLux.LightAPI(light)
        assert api.GetIntensityAttr().Get() > 0
        assert not light.GetAttribute("visibleInPrimaryRay").Get()
        assert UsdLux.ShadowAPI(light).GetShadowEnableAttr().Get() == (
            light.GetTypeName() == "RectLight"
        )
        for collection in (
            api.GetLightLinkCollectionAPI(),
            api.GetShadowLinkCollectionAPI(),
        ):
            query = collection.ComputeMembershipQuery()
            for path in (
                "/World/Environment",
                "/World/Objects/christmas_dog",
                "/World/Objects/christmas_dino",
                "/World/Drone/body",
                "/World/Net/Floor",
            ):
                assert not query.IsPathIncluded(path)
            for gate in scene.gates.gates:
                assert query.IsPathIncluded(gate.prim_path + "/Visuals") == (
                    light.GetName() in ("Fill", gate.id)
                )
    assert len(report["instances"]) == 2
    assert report["layout_sha256"] == sha256(PRACTICE.read_bytes()).hexdigest()
    for gate in report["instances"]:
        prim = stage.GetPrimAtPath(gate["prim_path"])
        assert len(colliders(prim)) == 21
        assert not any(p.HasAPI(physics.RigidBodyAPI) for p in usd.PrimRange(prim))
        mesh = next(
            p for p in usd.PrimRange(prim.GetChild("Visuals")) if p.IsA(geometry.Mesh)
        )
        material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
        assert str(material.GetPath()) == gate["prim_path"] + "/Looks/WhitePVC"
        connector = next(
            p
            for p in usd.PrimRange(prim.GetChild("Visuals").GetChild("Connectors"))
            if p.IsA(geometry.Mesh)
        )
        connector_material, _ = UsdShade.MaterialBindingAPI(
            connector
        ).ComputeBoundMaterial()
        assert (
            str(connector_material.GetPath())
            == gate["prim_path"] + "/Looks/ConnectorPVC"
        )
        assert (
            gate["materials"]["ConnectorPVC"]["roughness"]
            > gate["materials"]["WhitePVC"]["roughness"]
        )
        assert len(gate["passages"]) == 2
        assert gate["clearance_lower_bounds_m"]["spawn"] >= 0.3
        assert min(gate["clearance_lower_bounds_m"].values()) >= 0.1
    # Same shared composition method is invoked by Isaac, without importing Kit here.
    second = usd.Stage.CreateInMemory()
    scene.compose_geometry(second)
    assert (
        stage.GetRootLayer().ExportToString() == second.GetRootLayer().ExportToString()
    )
    episode = Episode(tmp_path / "episode", {"gate_layout": report})
    episode.event("reset", 0)
    episode.close("configuration_test", 0)
    stored = json.loads((tmp_path / "episode/manifest.json").read_text())
    assert stored["gate_layout"] == report
    assert not report["isaac_runtime_verified"]
    assert sha256(SCENE.read_bytes()).hexdigest() == scene_hash
    assert sha256(asset_path().read_bytes()).hexdigest() == source_hash


@pytest.mark.parametrize(
    "yaw,normal",
    [(0, [0, 1, 0]), (90, [-1, 0, 0]), (-90, [1, 0, 0]), (180, [0, -1, 0])],
)
def test_yaml_yaw_maps_native_passage_axis_in_usd(
    layout_file: Path, yaw: int, normal: list[int]
) -> None:
    usd, geometry, _, _ = usd_modules()
    data = yaml.safe_load(layout_file.read_text())
    data["gates"] = [data["gates"][0]]
    data["gates"][0].update(yaw_deg=yaw, position_m=[0.3, -0.4, 0])
    layout_file.write_text(yaml.safe_dump(data))
    layout = Layout.read(layout_file)
    stage = usd.Stage.CreateInMemory()
    layout.compose(stage)
    gate = layout.gates[0]
    actual = np.asarray(
        geometry.Xformable(
            stage.GetPrimAtPath(gate.prim_path)
        ).ComputeLocalToWorldTransform(usd.TimeCode.Default())
    ).T
    assert np.allclose(actual[:3, 1], normal, atol=1e-8)
    assert np.allclose(actual[:3, 3], [0.3, -0.4, 0])
    assert np.allclose(actual[:3, :3].T @ actual[:3, :3], np.eye(3))


@pytest.mark.parametrize(
    "case",
    [
        "duplicate",
        "unsafe_id",
        "wrong_type",
        "scale",
        "infinite",
        "bad_bool",
        "bad_position",
        "foreign_assets",
        "wrong_scene",
        "negative_margin",
        "floating",
        "outside",
        "spawn",
        "decoration",
        "gate_overlap",
    ],
)
def test_invalid_layout_rejected_before_runtime(layout_file: Path, case: str) -> None:
    usd, _, _, _ = usd_modules()
    data = yaml.safe_load(layout_file.read_text())
    first = data["gates"][0]
    match = ""
    if case == "duplicate":
        data["gates"][1]["id"] = first["id"]
        match = "duplicate"
    elif case == "unsafe_id":
        first["id"] = "../unsafe"
        match = "invalid gate id"
    elif case == "wrong_type":
        first["type"] = "stacked_dual_gate"
        match = "only stacked_single_gate"
    elif case == "scale":
        first["scale"] = 0.5
        match = "no scale"
    elif case == "infinite":
        first["yaw_deg"] = float("inf")
        match = "finite"
    elif case == "bad_bool":
        first["enabled"] = "false"
        match = "boolean"
    elif case == "bad_position":
        first["position_m"][0] = True
        match = "finite number"
    elif case == "foreign_assets":
        data["asset_root"] = "/tmp"
        match = "repository-owned"
    elif case == "wrong_scene":
        data["scene_id"] = "another_scene"
        match = "nighttime_net"
    elif case == "negative_margin":
        data["passage_clearance_m"] = -1
        match = "negative"
    elif case == "floating":
        first["position_m"][2] = 0.2
        match = "floor-standing"
    elif case == "outside":
        first["position_m"][0] = 10
        match = "outside net"
    elif case == "spawn":
        first.update(position_m=[0, -0.5894, 0], yaw_deg=90)
        match = "spawn"
    elif case == "decoration":
        first.update(position_m=[1.35, 0, 0], yaw_deg=0)
        match = "christmas_dog"
    else:
        duplicate = copy.deepcopy(first)
        duplicate["id"] = "second_gate"
        duplicate["number"] = 2
        data["gates"] = [first, duplicate]
        match = "PVCGates"
    layout_file.write_text(yaml.safe_dump(data))
    with pytest.raises(AssertionError, match=match):
        Scene.read(SCENE, layout_file).compose_geometry(usd.Stage.CreateInMemory())


def test_clear_aperture_is_not_just_a_point_ray(layout_file: Path) -> None:
    usd, geometry, physics, gf = usd_modules()
    scene = Scene.read(SCENE, layout_file)
    stage = usd.Stage.CreateInMemory()
    scene.compose_geometry(stage)
    assert scene.gates is not None
    gate = scene.gates.gates[0]
    # Block a portion of the inflated full-body corridor away from its center ray.
    point = transform(np.array([[0.30, 0, 0.6096]]), gate.matrix)[0]
    blocker = geometry.Cylinder.Define(stage, "/World/Objects/PassageBlocker")
    blocker.CreateRadiusAttr(0.03)
    blocker.CreateHeightAttr(0.15)
    blocker.AddTranslateOp().Set(gf.Vec3d(*point.tolist()))
    physics.CollisionAPI.Apply(blocker.GetPrim())
    with pytest.raises(
        AssertionError, match="full-Archer passage blocked.*PassageBlocker"
    ):
        validate_stage(stage, scene.settings, scene.gates, inspect_asset())


def test_empty_disabled_and_debug_layouts_preserve_scene(layout_file: Path) -> None:
    usd, geometry, physics, _ = usd_modules()
    baseline = usd.Stage.CreateInMemory()
    Scene.read(SCENE).compose_geometry(baseline)
    data = yaml.safe_load(layout_file.read_text())
    for gate in data["gates"]:
        gate["enabled"] = False
    layout_file.write_text(yaml.safe_dump(data))
    disabled = usd.Stage.CreateInMemory()
    scene = Scene.read(SCENE, layout_file)
    scene.compose_geometry(disabled)
    assert not scene.gate_report["instances"]
    assert scene.gate_report["layout"]["gates"] == data["gates"]
    assert (
        baseline.GetRootLayer().ExportToString()
        == disabled.GetRootLayer().ExportToString()
    )
    data["gates"] = []
    layout_file.write_text(yaml.safe_dump(data))
    empty = usd.Stage.CreateInMemory()
    Scene.read(SCENE, layout_file).compose_geometry(empty)
    assert (
        baseline.GetRootLayer().ExportToString()
        == empty.GetRootLayer().ExportToString()
    )
    debug = usd.Stage.CreateInMemory()
    Scene.read(SCENE, PRACTICE).compose_geometry(debug, debug=True)
    for prim in usd.PrimRange(debug.GetPrimAtPath("/World/PVCGates")):
        if prim.HasAPI(physics.CollisionAPI):
            assert (
                geometry.Imageable(prim).ComputeVisibility()
                == geometry.Tokens.inherited
            )
            assert geometry.Imageable(prim).ComputePurpose() == geometry.Tokens.default_
            assert physics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()


def test_explicit_generation_is_reproducible_and_never_overwrites(
    tmp_path: Path,
) -> None:
    generated = []
    for name in ("one.yaml", "two.yaml"):
        path = tmp_path / name
        result = subprocess.run(
            [
                str(ROOT / "scripts/run_vla_cpu.sh"),
                "-m",
                "drone_vla.gates",
                "generate",
                "--layout",
                str(path),
                "--seed",
                "42",
                "--count",
                "2",
            ],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        assert json.loads(result.stdout)["enabled_gates"] == 2
        generated.append(path.read_bytes())
    assert generated[0] == generated[1]
    result = subprocess.run(
        [
            str(ROOT / "scripts/run_vla_cpu.sh"),
            "-m",
            "drone_vla.gates",
            "generate",
            "--layout",
            str(tmp_path / "one.yaml"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0 and "NEW layout filename" in result.stderr
    assert (tmp_path / "one.yaml").read_bytes() == generated[0]


def test_warehouse_gate_orientation_reaches_the_model_map_and_passage_scorer() -> None:
    from drone_vla.trajectory_validation import Geometry
    from drone_vla.waypoint_policy import scene_map

    scene = Scene.read(
        ROOT / "configs/vla/warehouse_night_2.json",
        ROOT / "configs/vla/gate_layouts/warehouse_prisms.yaml",
    )
    study = ROOT / "docs/vla/evidence/warehouse_prisms"
    geo = Geometry.from_scene(scene)
    centers = {}
    clearance_radius = float(np.linalg.norm(DRONE_SIZE) / 2)
    for portal in scene_map(study)["portals"]:
        gate, name = portal["id"].split(".")
        opening = name.removesuffix("_opening")
        pos = np.array(portal["center"])
        fixture = json.loads(
            (study / "verification" / f"{gate}_{opening}.json").read_text()
        )
        path = np.array(fixture["world_xyz_yaw"])[:, :3]
        times = np.arange(len(path)) * fixture["step_s"]
        events = geo.score(path, times, fixture["expected_passages"], clearance_radius)
        assert len(events) == 1 and np.allclose(events[0]["position"], pos)
        centers[opening] = pos
    assert set(centers) == {"left", "right", "lower", "upper"}
    assert np.allclose(centers["right"] - centers["left"], [1.2692, 0, 0])
    assert np.allclose(centers["upper"] - centers["lower"], [0, 0, 1.2692])
