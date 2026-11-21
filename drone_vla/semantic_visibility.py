"""Render object contribution labels with identical Gaussian geometry and opacity.

A separate fused volume replaces SH appearance with constant class colors. It
preserves the renderer's splat occlusion without running a detector or VIO.
Labels measure visible contribution, not recognizability by a learned model.
"""

import argparse
import importlib
import json
import math
import subprocess
import sys
import traceback
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from drone_vla.scene import Scene
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import dump_json

PALETTE = {"christmas_dog": [1, 0, 0], "christmas_dino": [0, 1, 0]}


def export(scene_path: Path, output: Path) -> dict[str, Any]:
    exporter: Any = importlib.import_module("threedgrut.export.usd.nurec.exporter")
    importer: Any = importlib.import_module("threedgrut.export.importers")
    adapter: Any = importlib.import_module("threedgrut.export.adapter")
    partition: Any = importlib.import_module("threedgrut.export.partition")
    accessor: Any = importlib.import_module("threedgrut.export.accessor")
    scene = Scene.read(scene_path)
    original = json.loads(scene.composite.with_suffix(".json").read_text())
    assert digest(scene.composite) == original["sha256"]
    attributes, sources = [], []
    for source in original["sources"]:
        path = scene.assets.parent / source["path"]
        assert digest(path) == source["sha256"]
        attrs, caps = importer.PLYImporter(max_sh_degree=3).load(path)
        matrix = np.array(source["world_from_training"])
        attrs = partition.apply_frame_to_attributes(attrs, matrix, caps.sh_degree)
        attrs.scales += np.log(np.linalg.norm(matrix[:3, 0]))
        assert attrs.num_gaussians == source["count"]
        geometry = {
            key: sha256(getattr(attrs, key).tobytes()).hexdigest()
            for key in ("positions", "rotations", "scales", "densities")
        }
        color = np.array(PALETTE.get(path.stem, [0, 0, 0]))
        attrs.albedo[:] = (color - 0.5) / 0.28209479177387814
        attrs.specular[:] = 0
        assert geometry == {
            key: sha256(getattr(attrs, key).tobytes()).hexdigest() for key in geometry
        }
        attributes.append(attrs)
        sources.append({**source, "geometry_sha256": geometry, "color": color.tolist()})
    combined = accessor.GaussianAttributes(
        **{
            f.name: np.concatenate([getattr(a, f.name) for a in attributes])
            for f in fields(attributes[0])
        }
    )
    assert not output.exists(), "Refusing to overwrite visibility asset"
    output.parent.mkdir(parents=True, exist_ok=True)
    exporter.NuRecExporter(export_cameras=False, export_post_processing=False).export(
        adapter.AttributesExportAdapter(combined, caps, is_preactivation=True),
        output.resolve(),
        apply_coordinate_transform=False,
    )
    manifest = {
        "schema": "gaussian_contribution_labels_v1",
        "source_composite_sha256": digest(scene.composite),
        "scene_sha256": digest(scene.path),
        "exporter_commit": original["exporter_commit"],
        "sources": sources,
        "palette": PALETTE,
        "sha256": digest(output),
        "method": "Same Gaussian position/rotation/scale/opacity, constant class SH; no geometry edits",
    }
    dump_json(output.with_suffix(".json"), manifest)
    return manifest


def label_pixels(rgb: np.ndarray) -> np.ndarray:
    """Conservative dominant-color labels; ambiguous mixtures remain unlabeled."""
    r, g, b = np.moveaxis(rgb.astype(float), -1, 0)
    labels = np.zeros(rgb.shape[:2], dtype=np.uint8)
    labels[(r > 40) & (r > 1.5 * g) & (r > 1.5 * b)] = 1
    labels[(g > 40) & (g > 1.5 * r) & (g > 1.5 * b)] = 2
    labels[
        (np.minimum(r, b) > 40)
        & (np.abs(r - b) < 0.3 * np.maximum(r, b))
        & (g < 0.3 * np.minimum(r, b))
    ] = 3
    labels[
        (np.minimum(g, b) > 40)
        & (np.abs(g - b) < 0.3 * np.maximum(g, b))
        & (r < 0.3 * np.minimum(g, b))
    ] = 4
    return labels


def audit_in_app(batch: Path, volume: Path, limit: int, app: Any) -> None:
    import isaaclab.sim as sim_utils
    import omni.usd
    from PIL import Image
    from pxr import Gf, UsdGeom, UsdShade

    from drone_vla.flight_render import configure_rendering, inspect_physics_episode
    from drone_vla.missions import Mission
    from flightstack_sim.camera import RGBCamera

    info = json.loads((batch / "batch_manifest.json").read_text())
    assert digest(Path(info["suite"])) == info["suite_sha256"]
    entries = info["episodes"][: limit or None]
    assert entries
    mission = Mission.read(Path(info["suite"]), entries[0]["mission"])
    metadata = json.loads(volume.with_suffix(".json").read_text())
    assert metadata["sha256"] == digest(volume)
    assert metadata["source_composite_sha256"] == digest(mission.scene.composite)
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=1 / 120, device="cpu", use_fabric=False)
    )
    mission.scene.compose()
    render_settings = configure_rendering()
    context: Any = omni.usd.get_context()
    stage = context.get_stage()
    environment = stage.GetPrimAtPath("/World/Environment")
    environment.GetReferences().ClearReferences()
    environment.GetReferences().AddReference(str(volume.resolve()))
    # Unique opaque gate labels share precisely the original meshes/depth.
    assert mission.scene.gates is not None
    gate_labels = {}
    enabled = [g for g in mission.scene.gates.gates if g.enabled]
    assert len(enabled) <= 2, "Extend the label palette before adding gates"
    for i, gate in enumerate(enabled):
        material = UsdShade.Material.Define(
            stage, f"/World/VisibilityMaterials/Gate{i}"
        )
        shader = UsdShade.Shader.Define(
            stage, f"/World/VisibilityMaterials/Gate{i}/Shader"
        )
        shader.CreateIdAttr("UsdPreviewSurface")
        from pxr import Sdf

        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(0, 0, 0)
        )
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*([1, 0, 1] if i == 0 else [0, 1, 1]))
        )
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(gate.prim_path)).Bind(
            material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
        )
        gate_labels[gate.number] = 3 + i
    camera = mission.data["camera"]
    width, height = camera["resolution"]
    focal = width / (2 * math.tan(math.radians(camera["hfov_deg"]) / 2))
    prim = UsdGeom.Camera.Define(stage, "/World/VisibilityCamera")
    op = prim.AddTransformOp()
    prim.CreateFocalLengthAttr(20.0)
    prim.CreateHorizontalApertureAttr(20 * width / focal)
    prim.CreateVerticalApertureAttr(20 * height / focal)
    prim.CreateClippingRangeAttr(Gf.Vec2f(0.03, 200))
    sensor = RGBCamera(
        str(prim.GetPath()),
        width,
        height,
        np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]]),
        "cpu",
    )
    sim.reset()
    sensor.initialize()
    reports = []
    for entry in entries:
        folder = batch / entry["folder"]
        if (folder / "visibility/validation.json").exists():
            from drone_vla.flight_audit import inspect_visibility

            current = Mission.read(Path(info["suite"]), entry["mission"])
            checked = inspect_visibility(folder, current, volume)
            assert checked["passed"], f"Existing rejected visibility: {folder}"
            reports.append(
                {
                    "folder": entry["folder"],
                    **json.loads((folder / "visibility/validation.json").read_text()),
                }
            )
            continue
        flight = inspect_physics_episode(folder)
        assert flight["physics_passed"]
        mission = Mission.read(Path(info["suite"]), entry["mission"])
        meta = json.loads((folder / "mission.json").read_text())
        frames = [
            json.loads(s)
            for s in (folder / "physx/frames.jsonl").read_text().splitlines()
        ]
        with np.load(folder / "physx/physics.npz", allow_pickle=False) as data:
            phase_indices = data["step_index"].astype(int)
        destination = folder / "visibility"
        destination.mkdir(exist_ok=False)
        rows: list[dict[str, Any]] = []
        for frame in frames:
            assert app.is_running()
            pose = np.array(frame["T_world_camera_optical"])
            op.Set(Gf.Matrix4d((pose @ np.diag([1.0, -1.0, -1.0, 1.0])).T.tolist()))
            # Flush temporal history at the start of an episode, then follow the
            # identical camera/frame order used for RGB collection.
            if not rows:
                for _ in range(16):
                    sensor.render_view(sim.render)
            rgb = sensor.capture_rgb(sim.render).copy()
            assert np.allclose(sensor.optical_pose(), pose, atol=1e-3, rtol=0)
            labels = label_pixels(rgb)
            frame_id = frame["frame_id"]
            Image.fromarray(labels).save(destination / f"{frame_id:08d}.png")
            if frame_id in (0, len(frames) // 2, len(frames) - 1):
                Image.fromarray(rgb).save(destination / f"debug_{frame_id:08d}.png")
            rows.append(
                {
                    "frame_id": frame_id,
                    "tick": frame["tick"],
                    "phase": int(phase_indices[frame["tick"]]),
                    "pixels": np.bincount(labels.ravel(), minlength=5).tolist(),
                }
            )
        failures = []
        phase_reports = []
        minimum_pixels = max(64, round(width * height * 0.002))
        for idx, phase in enumerate(meta["phases"]):
            if phase["attention"] not in ("visible", "absent"):
                continue
            target = phase["target"]["name"]
            label = {"christmas_dog": 1, "christmas_dino": 2}.get(target)
            if label is None:
                label = gate_labels[phase["requirements"]["gate"]]
            selected = [r for r in rows if r["phase"] == idx]
            counts = np.array([r["pixels"][label] for r in selected])
            # 'Absent' uses a low noise floor, much stricter than the visible threshold.
            good = (
                counts >= minimum_pixels
                if phase["attention"] == "visible"
                else counts < 16
            )
            fraction = float(good.mean()) if len(good) else 0.0
            longest = current = 0
            for hit in good:
                current = current + 1 if hit else 0
                longest = max(longest, current)
            passed = (
                fraction >= mission.data["attention"]["minimum_visible_fraction"]
                and longest / mission.data["rates"]["capture_hz"]
                >= mission.data["attention"]["minimum_dwell_s"]
            )
            distractor = phase["requirements"].get("distractor")
            if distractor and phase["attention"] == "visible":
                other = {"christmas_dog": 1, "christmas_dino": 2}[distractor]
                passed &= bool(
                    np.mean([r["pixels"][other] >= minimum_pixels for r in selected])
                    >= mission.data["attention"]["minimum_visible_fraction"]
                )
            phase_reports.append(
                {
                    "phase": phase["id"],
                    "passed": bool(passed),
                    "fraction": fraction,
                    "minimum_pixels": int(counts.min()) if len(counts) else 0,
                }
            )
            if not passed:
                failures.append(phase["id"])
        report = {
            "passed": not failures,
            "failures": failures,
            "phases": phase_reports,
            "frames": len(rows),
            "minimum_visible_pixels": minimum_pixels,
            "maximum_absent_pixels": 15,
            "volume_sha256": metadata["sha256"],
            "render_settings": render_settings,
            "physics_sha256": digest(folder / "physx/physics.npz"),
            "frames_sha256": digest(folder / "physx/frames.jsonl"),
            "method": "rendered class-color contribution with unchanged Gaussian opacity and geometry; ambiguous mixtures excluded",
        }
        (destination / "frames.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        dump_json(destination / "validation.json", report)
        reports.append({"folder": entry["folder"], **report})
        print(
            "VISIBILITY_EPISODE_COMPLETE",
            entry["folder"],
            report["passed"],
            failures,
            flush=True,
        )
    dump_json(batch / "rendered_visibility.json", reports)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--scene", type=Path, default=Path("configs/vla/nighttime_net.json"))
    e.add_argument("--output", type=Path, required=True)
    a = sub.add_parser("audit")
    a.add_argument("--batch", type=Path, required=True)
    a.add_argument("--volume", type=Path, required=True)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--worker", action="store_true")
    a.add_argument("--token", default="")
    args = parser.parse_args()
    if args.command == "export":
        export(args.scene, args.output)
        return 0
    if not args.worker:
        token = str(uuid4())
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "drone_vla.semantic_visibility",
                *sys.argv[1:],
                "--worker",
                "--token",
                token,
            ],
            check=False,
        )
        marker = args.batch / "visibility_complete.json"
        return int(
            bool(process.returncode)
            or not marker.exists()
            or json.loads(marker.read_text())["token"] != token
            or not json.loads(marker.read_text())["passed"]
        )
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
    try:
        audit_in_app(args.batch, args.volume, args.limit, app)
        reports = json.loads((args.batch / "rendered_visibility.json").read_text())
        dump_json(
            args.batch / "visibility_complete.json",
            {"token": args.token, "passed": all(r["passed"] for r in reports)},
        )
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
