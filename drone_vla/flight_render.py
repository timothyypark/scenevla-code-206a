"""Run accepted references through PhysX and record their actual mounted camera.

Every invocation has a completion token: Kit shutdown cannot disguise failure.
Rendered object visibility is checked in a separate contribution-label pass.
"""

import argparse
import importlib
import json
import math
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from drone_vla.flight_collection import CollectionPlant, controller_imports, rollout
from drone_vla.flight_validation import validate_trace
from drone_vla.missions import Mission
from drone_vla.synthetic import source_provenance
from drone_vla.synthetic_recording import Recording, digest
from drone_vla.trajectory import OPTICAL_TO_RIG, Trajectory, dump_json


def configure_rendering() -> dict[str, Any]:
    """Avoid temporal DLSS ghosts across episode camera cuts, in RGB and labels."""
    replicator: Any = importlib.import_module("omni.replicator.core")
    settings: Any = importlib.import_module("carb.settings").get_settings()
    replicator.settings.set_render_rtx_realtime(antialiasing="FXAA")
    settings.set("/rtx/post/motionblur/enabled", False)
    return {"antialiasing": "FXAA", "motion_blur": False}


def collect(batch: Path, limit: int, token: str, lossless: bool) -> None:
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
    try:
        collect_in_app(batch, limit, app, lossless)
        dump_json(batch / "physics_collection_complete.json", {"token": token})
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)


def collect_in_app(batch: Path, limit: int, app: Any, lossless: bool) -> None:
    import omni.usd
    import torch
    from pxr import Gf, UsdGeom

    from drone_vla.flight_media import ArchiveRecording
    from flightstack_sim.camera import RGBCamera
    from flightstack_sim.physx import PhysxPlant

    controller_imports()
    batch_info = json.loads((batch / "batch_manifest.json").read_text())
    suite = Path(batch_info["suite"])
    assert digest(suite) == batch_info["suite_sha256"], "Suite changed; regenerate"
    entries = batch_info["episodes"][: limit or None]
    assert entries, "No CPU-qualified episodes"
    completed = {}
    for entry in entries:
        folder = batch / entry["folder"]
        if (folder / "physx/flight_complete.json").exists():
            checked = inspect_physics_episode(folder)
            assert checked["physics_passed"], f"Existing rejected flight: {folder}"
            completed[entry["folder"]] = checked
    if len(completed) == len(entries):
        dump_json(batch / "physics_collection.json", list(completed.values()))
        return
    first = entries[0]
    mission = Mission.read(suite, first["mission"])
    tr = Trajectory.read(batch / first["folder"] / "reference.npz")

    class FlightPlant(PhysxPlant):
        # Match CPU dynamics, including horizontal-only drag.
        wrench = CollectionPlant.wrench

    plant = FlightPlant(
        Path(mission.data["hardware"]),
        1 / mission.data["rates"]["physics_hz"],
        tr.points[0],
        float(tr.angles[0, 0]),
        build_scene=mission.scene.compose,
        device="cpu",
    )
    render_settings = configure_rendering()
    context: Any = omni.usd.get_context()
    stage = context.get_stage()
    # The synthetic camera is co-located with the body COM. Hide visual body meshes
    # from its near plane, retaining all physical collision geometry.
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Drone")).MakeInvisible()
    camera_path = "/World/CollectionCamera"
    prim = UsdGeom.Camera.Define(stage, camera_path)
    op = prim.AddTransformOp()
    camera = mission.data["camera"]
    width, height = camera["resolution"]
    focal = width / (2 * math.tan(math.radians(camera["hfov_deg"]) / 2))
    prim.CreateFocalLengthAttr(20.0)
    prim.CreateHorizontalApertureAttr(20 * width / focal)
    prim.CreateVerticalApertureAttr(20 * height / focal)
    prim.CreateClippingRangeAttr(Gf.Vec2f(0.03, 200))
    sensor = RGBCamera(
        camera_path,
        width,
        height,
        np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]]),
        "cpu",
    )
    plant.sim.reset()
    sensor.initialize()
    reports = []
    for entry in entries:
        if entry["folder"] in completed:
            reports.append(completed[entry["folder"]])
            continue
        folder = batch / entry["folder"]
        destination = folder / "physx"
        assert not destination.exists(), f"Refusing to overwrite {destination}"
        destination.mkdir()
        mission = Mission.read(suite, entry["mission"])
        assert mission.data["camera"]["resolution"] == [width, height]
        assert mission.data["camera"]["hfov_deg"] == camera["hfov_deg"]
        provenance = entry["provenance"]
        for key, path in (
            ("hardware_sha256", Path(mission.data["hardware"])),
            ("scene_sha256", mission.scene.path),
            ("composite_sha256", mission.scene.composite),
            ("layout_sha256", Path(mission.data["gate_layout"])),
        ):
            assert digest(path) == provenance[key], f"changed {key}"
        assert digest(folder / "reference.npz") == entry["reference_sha256"]
        assert digest(folder / "executed.npz") == entry["executed_sha256"]
        tr = Trajectory.read(folder / "reference.npz")
        meta = json.loads((folder / "mission.json").read_text())
        trial = next(t for t in mission.data["trials"] if t["name"] == "nominal")
        plant.fixture_pose = np.r_[
            tr.points[0],
            np.roll(Rotation.from_euler("z", tr.angles[0, 0]).as_quat(), 1),
        ]
        plant.reset_fixture()
        inertia = np.diag(mission.hardware["physical"]["inertia_kg_m2"]).reshape(1, 9)
        plant.body.root_physx_view.set_inertias(
            torch.tensor(inertia, dtype=torch.float32), indices=torch.tensor([0])
        )
        mount = (
            Rotation.from_euler(
                "y", -mission.data["camera"]["pitch_deg"], degrees=True
            ).as_matrix()
            @ OPTICAL_TO_RIG
        )
        initial = np.eye(4)
        initial[:3, :3] = plant.rotation.as_matrix() @ mount
        initial[:3, 3] = plant.p

        def place(pose: np.ndarray) -> None:
            # This view is rigidly derived from the ACTUAL physical body; it never
            # writes the body pose and has no independently commanded orientation.
            op.Set(Gf.Matrix4d((pose @ np.diag([1.0, -1.0, -1.0, 1.0])).T.tolist()))

        place(initial)
        for _ in range(16):
            sensor.render_view(plant.sim.render)
        manifest = {
            "schema": "dynamic_flight_episode_v1",
            "mission": mission.data,
            "source": source_provenance(),
            "render_settings": render_settings,
            "provenance": provenance,
            "reference_sha256": entry["reference_sha256"],
            "camera": {
                **mission.data["camera"],
                "intrinsics": [focal, focal, width / 2, height / 2],
                "T_body_optical_rotation": mount.tolist(),
            },
            "timing": "integer simulation ticks; controller, motors and PhysX share simulation time",
            "controller": "pinned_geometric_with_simulated_rate_servo",
            "world_frame": "nighttime_net_world",
            "body_frame": "FLU",
            "optical_frame": "RDF",
            "quaternion": "Hamilton wxyz",
            "state_units": "meters, seconds, Newtons, radians; world velocity, body angular velocity",
            "training_ready": False,
            "rendered_visibility_verified": False,
            "body_visuals_hidden": True,
        }
        recorder = (ArchiveRecording if lossless else Recording)(destination, manifest)
        physics_hz = mission.data["rates"]["physics_hz"]
        image_stride = physics_hz // mission.data["rates"]["capture_hz"]
        state_stride = physics_hz // mission.data["rates"]["state_hz"]

        def observe(
            tick: int,
            sample: dict[str, Any],
            image_stride: int = image_stride,
            state_stride: int = state_stride,
            physics_hz: int = physics_hz,
            recorder: Recording = recorder,
        ) -> None:
            assert app.is_running(), "cancelled"
            sample.update(tick=tick, t_wall=time.monotonic())
            if tick % image_stride == 0:
                pose = sample["T_world_camera_optical"]
                place(pose)
                rgb = sensor.capture_rgb(plant.sim.render).copy()
                actual = sensor.optical_pose()
                assert np.allclose(actual, pose, atol=1e-3, rtol=0), (
                    "camera/state mismatch"
                )
                frame = tick // image_stride
                recorder.enqueue(
                    rgb,
                    {
                        "frame_id": frame,
                        "tick": tick,
                        "t_sim": tick / physics_hz,
                        "T_world_camera_optical": actual.tolist(),
                        "image": f"images/{frame:08d}.png",
                    },
                )
            if tick % state_stride == 0:
                recorder.sample(sample)

        try:
            trace = rollout(mission, tr, meta, trial, plant, observe)
            summary = recorder.close("finished")
            assert not summary["recording_error"] and summary["dropped_frames"] == 0
            np.savez_compressed(destination / "physics.npz", **trace)
            validation = validate_trace(mission, meta, trace)
            dump_json(destination / "validation.json", validation)
            report = inspect_physics_episode(folder)
            reports.append(report)
            inventory = {
                str(p.relative_to(destination)): {
                    "sha256": digest(p),
                    "bytes": p.stat().st_size,
                }
                for p in sorted(destination.rglob("*"))
                if p.is_file()
            }
            dump_json(destination / "integrity.json", inventory)
            dump_json(
                destination / "flight_complete.json",
                {
                    "physics_passed": validation["passed"],
                    "training_ready": False,
                    "integrity_sha256": digest(destination / "integrity.json"),
                },
            )
            print("PHYSICS_EPISODE_COMPLETE", folder, validation["passed"], flush=True)
            assert validation["passed"], validation["failures"]
        except BaseException as exc:
            recorder.close("failed")
            dump_json(destination / "failure.json", {"error": repr(exc)})
            raise
    dump_json(batch / "physics_collection.json", reports)
    from drone_vla.mission_preview import preview

    preview(batch)


def inspect_physics_episode(folder: Path) -> dict[str, Any]:
    import yaml

    from drone_vla.flight_media import recorded_images
    from drone_vla.scene import Scene
    from drone_vla.synthetic_recording import states
    from drone_vla.trajectory_validation import Geometry

    destination = folder / "physx"
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["schema"] == "dynamic_flight_episode_v1"
    complete = destination / "flight_complete.json"
    if complete.exists():
        assert json.loads(complete.read_text())["integrity_sha256"] == digest(
            destination / "integrity.json"
        )
        for name, item in json.loads(
            (destination / "integrity.json").read_text()
        ).items():
            path = destination / name
            assert (
                path.stat().st_size == item["bytes"] and digest(path) == item["sha256"]
            ), f"corrupt {name}"
    config = manifest["mission"]
    scene = Scene.read(Path(config["scene"]), Path(config["gate_layout"]))
    mission = Mission(
        config,
        scene,
        Geometry.from_scene(scene),
        yaml.safe_load(Path(config["hardware"]).read_text()),
    )
    for key, path in (
        ("hardware_sha256", Path(config["hardware"])),
        ("scene_sha256", scene.path),
        ("composite_sha256", scene.composite),
        ("layout_sha256", Path(config["gate_layout"])),
    ):
        assert digest(path) == manifest["provenance"][key], f"changed {key}"
    assert digest(folder / "reference.npz") == manifest["reference_sha256"]
    with np.load(destination / "physics.npz", allow_pickle=False) as archive:
        trace = {key: archive[key] for key in archive.files}
    summary = json.loads((destination / "summary.json").read_text())
    assert summary["dropped_frames"] == 0 and not summary["recording_error"]
    data = states(destination)
    rates = manifest["mission"]["rates"]
    count = len(trace["t_sim"])
    ticks = np.arange(0, count, rates["physics_hz"] // rates["state_hz"])
    assert np.array_equal(data["tick"], ticks)
    for key in trace.keys() & data.keys():
        np.testing.assert_allclose(data[key], trace[key][ticks], atol=1e-10, rtol=0)
    frames = [
        json.loads(line)
        for line in (destination / "frames.jsonl").read_text().splitlines()
    ]
    assert [f["tick"] for f in frames] == list(
        range(0, count, rates["physics_hz"] // rates["capture_hz"])
    )
    for i, (frame, pixels) in enumerate(
        zip(frames, recorded_images(destination, frames), strict=True)
    ):
        assert frame["frame_id"] == i and frame["image"] == f"images/{i:08d}.png"
        np.testing.assert_allclose(
            frame["T_world_camera_optical"],
            trace["T_world_camera_optical"][frame["tick"]],
            atol=1e-3,
            rtol=0,
        )
        assert list(pixels.shape[:2][::-1]) == manifest["camera"]["resolution"]
    reference = Trajectory.read(folder / "reference.npz").sample(trace["t_sim"])
    np.testing.assert_allclose(
        trace["reference_position"], reference["position"], atol=1e-10, rtol=0
    )
    np.testing.assert_array_equal(trace["step_index"], reference["step_index"])
    meta = json.loads((folder / "mission.json").read_text())
    assert meta["mission"] == config
    validation = validate_trace(mission, meta, trace)
    return {
        "folder": folder.name,
        "frames": len(frames),
        "states": len(ticks),
        "physics_steps": count - 1,
        "physics_passed": validation["passed"],
        "recording_valid": True,
        "training_ready": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--lossless",
        action="store_true",
        help="Record directly to pixel-verified rgb.mkv",
    )
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--token", default="")
    args = parser.parse_args()
    if args.worker:
        collect(args.batch, args.limit, args.token, args.lossless)
        return 0
    token = str(uuid4())
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "drone_vla.flight_render",
            *sys.argv[1:],
            "--worker",
            "--token",
            token,
        ]
    )
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda signum, frame: process.send_signal(signum))
    status = process.wait()
    marker = args.batch / "physics_collection_complete.json"
    return int(
        bool(status)
        or not marker.exists()
        or json.loads(marker.read_text())["token"] != token
    )


if __name__ == "__main__":
    raise SystemExit(main())
