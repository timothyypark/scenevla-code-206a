"""Real PhysX and rendered gate diagnostics; no firmware-flight claim."""

import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from drone_vla.gates import GATE_LIGHT_PATH, colliders, transform, usd_modules
from drone_vla.scene import Scene


def place_body(
    plant: Any, position: np.ndarray, yaw: float, velocity: np.ndarray
) -> None:
    plant.reset_fixture()
    rotation = Rotation.from_euler("z", yaw)
    pose = np.r_[position, np.roll(rotation.as_quat(), 1)]
    plant.body.write_root_pose_to_sim(
        torch.tensor(pose[None], dtype=torch.float32, device=plant.sim.device)
    )
    plant.body.write_root_velocity_to_sim(
        torch.tensor(
            np.r_[velocity, np.zeros(3)][None],
            dtype=torch.float32,
            device=plant.sim.device,
        )
    )
    plant.p, plant.v, plant.rotation = position.copy(), velocity.copy(), rotation


def physics_checks(plant: Any, contacts: Any, scene: Scene) -> dict[str, Any]:
    """Move the actual Archer body through both apertures and into frame parts.

    Gravity is disabled only for these unpowered, straight-line diagnostics, then
    restored. The plant, body shape, mass, inertia and collision solver are real.
    """
    assert scene.gates is not None
    usd, geometry, _, _ = usd_modules()
    context: Any = importlib.import_module("omni.usd").get_context()
    stage = context.get_stage()
    query = importlib.import_module("omni.physx").get_physx_scene_query_interface()
    carb = importlib.import_module("carb")
    view = plant.body.root_physx_view
    gravity = view.get_disable_gravities().clone()
    indices = torch.tensor([0], dtype=torch.int32, device="cpu")
    results = {}
    view.set_disable_gravities(torch.ones_like(gravity), indices)
    try:
        for gate in scene.gates.gates:
            if not gate.enabled:
                continue
            prim = stage.GetPrimAtPath(gate.prim_path)
            before = geometry.Xformable(prim).ComputeLocalToWorldTransform(
                usd.TimeCode.Default()
            )
            low = np.asarray(prim.GetAttribute("gate:flightCorridorMins").Get())
            high = np.asarray(prim.GetAttribute("gate:flightCorridorMaxs").Get())
            centres = (low[:, 2] + high[:, 2]) / 2
            direction = gate.matrix[:3, 1]
            rays = {}
            # Park the drone away from the ray origins before querying.
            plant.reset_fixture()
            plant.step(np.zeros(4))
            for name, x, z, expected in (
                ("lower", 0.0, centres[0], ""),
                ("upper", 0.0, centres[1], ""),
                ("upright", -0.5894, centres[0], "single_vertical_0_left"),
                ("middle", 0.0, 1.199, "single_horizontal_1"),
                ("connector", -0.5894, 1.199, "single_level1_left_connector"),
            ):
                origin = transform(np.array([[x, -0.15, z]]), gate.matrix)[0]
                hit = query.raycast_closest(
                    carb.Float3(*origin), carb.Float3(*direction), 0.3
                )
                path = str(hit.get("collision", "")) if hit["hit"] else ""
                assert (
                    (expected in path and gate.prim_path in path)
                    if expected
                    else not hit["hit"]
                ), (gate.id, name, hit)
                rays[name] = path
            trajectories = {}
            for name, x, z, passage in (
                ("lower", 0.0, centres[0], True),
                ("upper", 0.0, centres[1], True),
                ("upright", -0.5894, centres[0], False),
                ("middle", 0.0, 1.199, False),
                ("connector", -0.5894, 1.199, False),
            ):
                start = transform(np.array([[x, -0.8, z]]), gate.matrix)[0]
                place_body(plant, start, np.deg2rad(gate.yaw_deg + 90), direction * 3)
                contacts.reset()
                peak_force = 0.0
                local = np.array([x, -0.8, z])
                for _ in range(400):
                    plant.step(np.zeros(4))
                    contacts.update(plant.dt, force_recompute=True)
                    peak_force = max(
                        peak_force, float(contacts.data.net_forces_w.norm().item())
                    )
                    local = transform(plant.p[None], np.linalg.inv(gate.matrix))[0]
                    if peak_force > 1e-5 or local[1] >= 0.8:
                        break
                if passage:
                    assert peak_force <= 1e-5 and local[1] >= 0.8, (
                        gate.id,
                        name,
                        local,
                        peak_force,
                    )
                    assert np.allclose(local[[0, 2]], [x, z], atol=0.01)
                else:
                    assert peak_force > 1e-5 and local[1] < 0, (
                        gate.id,
                        name,
                        local,
                        peak_force,
                    )
                trajectories[name] = {
                    "final_local_position_m": local.tolist(),
                    "peak_contact_force_n": peak_force,
                    "passed": True,
                }
            plant.reset_fixture()
            contacts.reset()
            plant.step(np.zeros(4))
            after = geometry.Xformable(prim).ComputeLocalToWorldTransform(
                usd.TimeCode.Default()
            )
            assert before == after, f"Gate moved after impact/reset: {gate.id}"
            results[gate.id] = {
                "raycasts": rays,
                "archer_trajectories": trajectories,
                "static_after_impacts_and_reset": True,
                "world_transform": np.asarray(after).T.tolist(),
            }
    finally:
        view.set_disable_gravities(gravity, indices)
        assert torch.equal(view.get_disable_gravities(), gravity)
        plant.reset_fixture()
        contacts.reset()
    return {
        "scope": "Unpowered actual Archer, gravity disabled only during straight-line clearance/impact diagnostics; not controlled flight",
        "instances": results,
        "gravity_restored": True,
    }


def capture_views(plant: Any, cameras: Any, folder: Path, scene: Scene) -> None:
    import cv2

    assert scene.gates is not None
    _, geometry, _, _ = usd_modules()
    context: Any = importlib.import_module("omni.usd").get_context()
    stage = context.get_stage()
    root = stage.GetPrimAtPath("/World/PVCGates")
    placements = [
        geometry.Imageable(stage.GetPrimAtPath(gate.prim_path))
        for gate in scene.gates.gates
        if gate.enabled
    ]
    evidence = {}
    for gate in scene.gates.gates:
        if not gate.enabled:
            continue
        position = transform(np.array([[0, -2.5, 0.8]]), gate.matrix)[0]
        place_body(plant, position, np.deg2rad(gate.yaw_deg + 90), np.zeros(3))
        plant.step(np.zeros(4))
        for _ in range(3):
            plant.sim.render()
        # The camera returns a view of its reusable readback buffer.
        rgb = cameras.capture_rgb(plant.sim.render).copy()
        light = stage.GetPrimAtPath(GATE_LIGHT_PATH)
        light.SetActive(False)
        for _ in range(8):
            plant.sim.render()
        unlit = cameras.capture_rgb(plant.sim.render).copy()
        light.SetActive(True)
        for _ in range(8):
            plant.sim.render()
        lighting: Any = importlib.import_module("pxr.UsdLux")
        keys = [
            lighting.ShadowAPI(prim)
            for prim in light.GetChildren()
            if prim.GetTypeName() == "RectLight"
        ]
        for key in keys:
            key.GetShadowEnableAttr().Set(False)
        for _ in range(8):
            plant.sim.render()
        no_shadows = cameras.capture_rgb(plant.sim.render).copy()
        for key in keys:
            key.GetShadowEnableAttr().Set(True)
        for _ in range(8):
            plant.sim.render()
        optical = cameras.optical_pose()
        body = np.eye(4)
        body[:3, :3], body[:3, 3] = plant.rotation.as_matrix(), plant.p
        assert np.allclose(optical, body @ cameras.body_from_camera, atol=1e-3)
        overlay = rgb.copy()
        gate_mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for points in colliders(root).values():
            camera = transform(points, np.linalg.inv(optical))
            projected = camera @ cameras.k.T
            visible = (projected[:, :2] / projected[:, 2:3])[camera[:, 2] > 0.05]
            if len(visible) > 2:
                hull = cv2.convexHull(visible.astype(np.float32)).astype(np.int32)
                cv2.polylines(overlay, [hull], True, (0, 255, 255), 1)
                cv2.fillConvexPoly(gate_mask, hull, (1,))
        # The grouping ancestor is an untyped USD prim, not an Imageable.
        for placement in placements:
            placement.MakeInvisible()
        for _ in range(3):
            plant.sim.render()
        without = cameras.capture_rgb(plant.sim.render).copy()
        light.SetActive(False)
        for _ in range(8):
            plant.sim.render()
        background_unlit = cameras.capture_rgb(plant.sim.render).copy()
        light.SetActive(True)
        for placement in placements:
            placement.MakeVisible()
        difference = np.abs(rgb.astype(float) - without.astype(float))
        changed = int(np.count_nonzero(difference.max(axis=2) > 20))
        for suffix, pixels in (
            ("", rgb),
            ("_colliders", overlay),
            ("_without_gates", without),
            ("_lights_off", unlit),
            ("_background_lights_off", background_unlit),
            ("_shadows_off", no_shadows),
        ):
            assert cv2.imwrite(
                str(folder / f"inspection_{gate.id}{suffix}.png"),
                cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR),
            )
        assert changed > 1000, (gate.id, changed)
        outside = cv2.dilate(gate_mask, np.ones((9, 9), dtype=np.uint8)) == 0
        inside = cv2.erode(gate_mask, np.ones((3, 3), dtype=np.uint8)) > 0
        light_difference = np.abs(rgb.astype(float) - unlit.astype(float))
        assert np.count_nonzero(inside) > 100
        evidence[gate.id] = {
            "body_position_m": plant.p.tolist(),
            "T_world_camera_optical": optical.tolist(),
            "intrinsics": cameras.k.tolist(),
            "changed_pixels_over_20": changed,
            "mean_absolute_rgb_difference": float(difference.mean()),
            "background_light_difference_mean": float(
                np.abs(without.astype(float) - background_unlit.astype(float)).mean()
            ),
            "background_light_difference_p99": float(
                np.percentile(
                    np.abs(without.astype(float) - background_unlit.astype(float)), 99
                )
            ),
            "light_difference_mean": float(light_difference.mean()),
            "outside_gate_light_difference_mean": float(
                light_difference[outside].mean()
            ),
            "outside_gate_light_difference_p99": float(
                np.percentile(light_difference[outside], 99)
            ),
            "gate_median_rgb": np.median(rgb[inside], axis=0).tolist(),
            "gate_lights_off_median_rgb": np.median(unlit[inside], axis=0).tolist(),
            "gate_rgb_p10": np.percentile(rgb[inside], 10, axis=0).tolist(),
            "gate_rgb_p90": np.percentile(rgb[inside], 90, axis=0).tolist(),
            "gate_shadow_difference_mean": float(
                np.abs(rgb.astype(float) - no_shadows.astype(float))[inside].mean()
            ),
        }
        # A closer fixed view makes the pipe curvature and molded joints
        # reviewable at the actual 640x360 sensor resolution.
        position = transform(np.array([[0, -1.15, 0.95]]), gate.matrix)[0]
        place_body(plant, position, np.deg2rad(gate.yaw_deg + 90), np.zeros(3))
        plant.step(np.zeros(4))
        for _ in range(8):
            cameras.render_view(plant.sim.render)
        detail = cameras.read_rgb().copy()
        assert cv2.imwrite(
            str(folder / f"inspection_{gate.id}_detail.png"),
            cv2.cvtColor(detail, cv2.COLOR_RGB2BGR),
        )
    plant.reset_fixture()
    (folder / "gate_views.json").write_text(json.dumps(evidence, indent=2))
