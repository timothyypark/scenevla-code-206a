"""Physical scene diagnostics, separate from firmware-driven flight evidence."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from drone_vla.scene import Scene


def capture_views(plant: Any, cameras: Any, folder: Path, scene: Scene) -> None:
    """Offline pose inspection only; these images are not flight episodes."""
    import cv2
    import omni.usd
    from pxr import Gf, Usd, UsdGeom

    context: Any = omni.usd.get_context()
    stage = context.get_stage()
    poses = {}
    for name, position in (
        ("both", [0, -2.1, 0.55]),
        ("dog", [1.35, -1.7, 0.65]),
        ("dino", [-1.35, -1.5, 0.55]),
    ):
        plant.reset_fixture()
        pose = torch.tensor(
            [[*position, 2**-0.5, 0, 0, 2**-0.5]],
            dtype=torch.float32,
            device=plant.sim.device,
        )
        plant.body.write_root_pose_to_sim(pose)
        plant.step(np.zeros(4))
        for _ in range(3):
            plant.sim.render()
        rgb = cameras.capture_rgb(plant.sim.render)
        poses[name] = {
            "body_position": plant.p.tolist(),
            "camera": cameras.optical_pose().tolist(),
        }
        assert cv2.imwrite(
            str(folder / f"inspection_{name}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        )
        if name == "both":
            overlay = rgb.copy()
            camera_from_world = np.linalg.inv(cameras.optical_pose())
            for obj in ("christmas_dog", "christmas_dino"):
                mesh = UsdGeom.Mesh(
                    stage.GetPrimAtPath(
                        f"/World/Objects/{obj}/Asset/ReconstructedAsset/CollisionGeometry/ConvexHull"
                    )
                )
                points = np.asarray(mesh.GetPointsAttr().Get())
                transform = np.asarray(
                    UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(
                        Usd.TimeCode.Default()
                    )
                ).T
                camera = (
                    camera_from_world
                    @ transform
                    @ np.c_[points, np.ones(len(points))].T
                ).T[:, :3]
                projected = camera @ cameras.k.T
                uv = projected[:, :2] / projected[:, 2:3]
                visible = uv[camera[:, 2] > 0.05].astype(np.float32)
                if len(visible) > 2:
                    hull = cv2.convexHull(visible).astype(np.int32)
                    cv2.polylines(overlay, [hull], True, (0, 255, 255), 2)
            assert cv2.imwrite(
                str(folder / "inspection_both_colliders.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
            )
            environment = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Environment"))
            references = environment.GetPrim().GetReferences()
            references.ClearReferences()
            references.AddReference(str(scene.assets / "nighttime_walk.usdz"))
            environment.AddTransformOp().Set(
                Gf.Matrix4d(
                    *np.asarray(scene.settings["world_from_splat"])
                    .T.reshape(-1)
                    .tolist()
                )
            )
            plant.step(np.zeros(4))
            for _ in range(3):
                plant.sim.render()
            rgb = cameras.capture_rgb(plant.sim.render)
            poses["without"] = {
                "body_position": plant.p.tolist(),
                "camera": cameras.optical_pose().tolist(),
            }
            assert cv2.imwrite(
                str(folder / "inspection_without_objects.png"),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            )
            environment.ClearXformOpOrder()
            references.ClearReferences()
            references.AddReference(str(scene.composite))
    plant.reset_fixture()
    (folder / "inspection_poses.json").write_text(json.dumps(poses, indent=2))
    if scene.gates is not None:
        from drone_vla.gate_validation import capture_views as capture_gate_views

        capture_gate_views(plant, cameras, folder, scene)


def physics_checks(plant: Any, contacts: Any, scene: Scene) -> dict[str, Any]:
    import carb
    import omni.physx
    import omni.usd
    from pxr import Usd, UsdGeom
    from scipy.spatial.distance import pdist

    plant.step(np.zeros(4))
    context: Any = omni.usd.get_context()
    stage = context.get_stage()
    sizes = {}
    manifest = json.loads(scene.composite.with_suffix(".json").read_text())
    for obj in scene.settings["objects"]:
        name = obj["name"]
        mesh = UsdGeom.Mesh(
            stage.GetPrimAtPath(
                f"/World/Objects/{name}/Asset/ReconstructedAsset/CollisionGeometry/ConvexHull"
            )
        )
        matrix = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        points = (
            np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3].T + matrix[:3, 3]
        )
        span = float(pdist(points).max())
        assert 0.95 * obj["max_span_m"] < span <= obj["max_span_m"] + 1e-6
        sizes[name] = {
            "collision_max_span_m": span,
            "visual_max_span_m": manifest["objects"][name]["max_span_m"],
            "axis_extents_m": np.ptp(points, axis=0).tolist(),
        }
    query = omni.physx.get_physx_scene_query_interface()
    hits: dict[str, str] = {}
    for name, origin, direction in (
        ("Floor", (0, 1.6, 2.5), (0, 0, -1)),
        ("Ceiling", (0, 1.6, 2.5), (0, 0, 1)),
        ("East", (0, 1.6, 2.5), (1, 0, 0)),
        ("West", (0, 1.6, 2.5), (-1, 0, 0)),
        ("North", (0, 0, 2.5), (0, 1, 0)),
        ("South", (0, 0, 2.5), (0, -1, 0)),
        ("christmas_dog", (1.35, 0, 3), (0, 0, -1)),
        ("christmas_dino", (-1.35, 0, 3), (0, 0, -1)),
    ):
        hit = query.raycast_closest(carb.Float3(*origin), carb.Float3(*direction), 10)
        assert hit["hit"] and name in str(hit["collision"]), (name, hit)
        hits[name] = str(hit["collision"])
    drops: dict[str, dict] = {}
    for name, position in (
        ("floor", [0, 0, 0.45]),
        ("dog", [1.35, 0, 2]),
        ("dino", [-1.35, 0, 2]),
    ):
        plant.reset_fixture()
        contacts.reset()
        pose = torch.tensor(
            [[*position, 1, 0, 0, 0]], dtype=torch.float32, device=plant.sim.device
        )
        plant.body.write_root_pose_to_sim(pose)
        force = 0.0
        for _ in range(600):
            plant.step(np.zeros(4))
            contacts.update(plant.dt, force_recompute=True)
            force = float(contacts.data.net_forces_w.norm().item())
            if force > 1e-5:
                break
        assert force > 1e-5, f"No physical {name} contact"
        drops[name] = {"contact_force_n": force, "position_m": plant.p.tolist()}
    plant.reset_fixture()
    contacts.reset()
    assert not scene.outside_net(plant.p, plant.rotation.as_matrix())
    result = {
        "raycasts": hits,
        "drops": drops,
        "object_sizes": sizes,
        "mass_kg": plant.model.mass,
        "inertia_kg_m2": plant.model.inertia.tolist(),
        "scope": "unpowered PhysX contacts; not flight",
    }
    if scene.gates is not None:
        from drone_vla.gate_validation import physics_checks as gate_physics_checks

        result["gates"] = gate_physics_checks(plant, contacts, scene)
    return result
