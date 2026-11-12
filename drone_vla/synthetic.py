"""Generate, preview, collect and inspect camera-only synthetic episodes."""

import argparse
import json
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

import numpy as np

from drone_vla.synthetic_recording import (
    calibration,
    digest,
    inspect_episode,
    validate_annotations,
)
from drone_vla.trajectory import Task, Trajectory, compile_trajectory, dump_json
from drone_vla.trajectory_preview import preview

ROOT = Path(__file__).resolve().parents[1]


def source_provenance() -> dict[str, Any]:
    return {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "implementation_sha256": {
            str(p.relative_to(ROOT)): digest(p)
            for parent in ("drone_vla", "flightstack_sim")
            for p in sorted((ROOT / parent).glob("*.py"))
        },
    }


def generate(task_path: Path, output: Path) -> dict[str, Any]:
    task = Task.read(task_path)
    output.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "schema": "synthetic_batch_v1",
        "task": task.data,
        "task_path": str(task.path),
        "scene_path": str(task.scene.path),
        "scene": task.scene.settings,
        "scene_sha256": digest(task.scene.path),
        "layout_path": str(task.scene.gates.path) if task.scene.gates else "",
        "geometry": task.geometry.data,
        "camera": calibration(task.data["camera"]),
        "composite_sha256": digest(task.scene.composite),
        "source": source_provenance(),
        "episodes": [],
        "failures": [],
    }
    seen: set[str] = set()
    with (output / "attempts.jsonl").open("w") as log:
        for episode in range(task.data["variation"]["episodes"]):
            for attempt in range(task.data["variation"]["max_attempts_per_episode"]):
                try:
                    trajectory, meta = compile_trajectory(task, episode, attempt)
                    from hashlib import sha256

                    signature = sha256(
                        trajectory.points.tobytes()
                        + trajectory.angles.tobytes()
                        + trajectory.durations.tobytes()
                    ).hexdigest()
                    assert signature not in seen, "duplicate trajectory"
                except AssertionError as exc:
                    log.write(
                        json.dumps(
                            {
                                "episode": episode,
                                "attempt": attempt,
                                "accepted": False,
                                "reason": str(exc),
                            }
                        )
                        + "\n"
                    )
                    log.flush()
                    continue
                seen.add(signature)
                folder = output / f"episode_{episode:06d}"
                folder.mkdir()
                trajectory.save(folder / "trajectory.npz")
                meta.update(
                    folder=folder.name,
                    trajectory_sha256=digest(folder / "trajectory.npz"),
                )
                meta["episode_uuid"] = str(
                    uuid5(
                        NAMESPACE_URL,
                        meta["trajectory_sha256"]
                        + json.dumps(task.data, sort_keys=True)
                        + str(episode),
                    )
                )
                dump_json(folder / "trajectory.json", meta)
                manifest["episodes"].append(meta)
                log.write(
                    json.dumps(
                        {"episode": episode, "attempt": attempt, "accepted": True}
                    )
                    + "\n"
                )
                log.flush()
                break
            else:
                manifest["failures"].append(
                    {"episode": episode, "reason": "attempt_budget_exhausted"}
                )
            dump_json(output / "batch_manifest.json", manifest)
    profiles = []
    for entry in manifest["episodes"]:
        tr = Trajectory.read(output / entry["folder"] / "trajectory.npz")
        profiles.append(tr.sample(np.linspace(0, tr.duration, 101))["position"])
    manifest["diversity"] = {
        "accepted": len(profiles),
        "rejected": len(manifest["failures"]),
        "mean_position_std_m": float(np.std(profiles, axis=0).mean())
        if profiles
        else 0.0,
    }
    dump_json(output / "batch_manifest.json", manifest)
    preview(output)
    return manifest


def collect(
    batch: Path, headless: bool, resume: bool, limit: int, run_token: str
) -> None:
    assert limit >= 0
    # Nothing from Isaac, ROS or any flightstack is imported by CPU commands.
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=headless, enable_cameras=True, device="cpu")
    try:
        collect_in_app(batch, launcher.app, resume, limit)
        dump_json(batch / "collection_complete.json", {"run_token": run_token})
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close(wait_for_replicator=False, skip_cleanup=True)


def collect_in_app(batch: Path, app: Any, resume: bool, limit: int) -> None:
    import importlib
    import resource
    from importlib.metadata import version

    import carb.settings
    import isaaclab.sim as sim_utils
    from pxr import Gf, UsdGeom

    from drone_vla.scene import Scene
    from drone_vla.synthetic_recording import Recording, complete_episode
    from flightstack_sim.camera import RGBCamera

    batch_info = json.loads((batch / "batch_manifest.json").read_text())
    camera = batch_info["camera"]
    state_hz = camera["state_hz"]
    stride = state_hz // camera["capture_hz"]
    scene = Scene.read(Path(batch_info["scene_path"]), Path(batch_info["layout_path"]))
    assert (
        digest(scene.path) == batch_info["scene_sha256"]
        and digest(scene.composite) == batch_info["composite_sha256"]
    ), "Scene changed since generation"
    assert (
        scene.gates is not None
        and scene.gates.digest == batch_info["geometry"]["gate_report"]["layout_sha256"]
    ), "Layout changed since generation"
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=1 / state_hz, device="cpu", use_fabric=False)
    )
    scene.compose()
    assert scene.gate_report == batch_info["geometry"]["gate_report"], (
        "Composed gate appearance changed; regenerate batch"
    )
    settings = carb.settings.get_settings()
    settings.set("/rtx/post/motionblur/enabled", False)
    context: Any = importlib.import_module("omni.usd").get_context()
    stage = context.get_stage()
    rig = UsdGeom.Xform.Define(stage, "/World/CollectionRig")
    op = rig.AddTransformOp()
    prim = UsdGeom.Camera.Define(stage, "/World/CollectionRig/Camera")
    mount = np.asarray(camera["T_rig_camera_optical"])
    prim.AddTransformOp().Set(
        Gf.Matrix4d((mount @ np.diag([1.0, -1.0, -1.0, 1.0])).T.tolist())
    )
    width, height = camera["resolution"]
    fx, fy, cx, cy = camera["intrinsics"]
    prim.CreateFocalLengthAttr(20.0)
    prim.CreateHorizontalApertureAttr(20 * width / fx)
    prim.CreateVerticalApertureAttr(20 * height / fy)
    prim.CreateClippingRangeAttr(Gf.Vec2f(*camera["clipping_m"]))
    sensor = RGBCamera(
        str(prim.GetPath()),
        width,
        height,
        np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]),
        "cpu",
    )
    sim.reset()
    sensor.initialize()
    assert not stage.GetPrimAtPath("/World/Drone")
    runtime = {
        name: version(name) for name in ("isaacsim", "isaaclab", "numpy", "torch")
    }
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    reports = []

    def place(pose: np.ndarray) -> None:
        op.Set(Gf.Matrix4d((pose @ np.linalg.inv(mount)).T.tolist()))

    for entry in batch_info["episodes"][: limit or None]:
        folder = batch / entry["folder"]
        assert digest(folder / "trajectory.npz") == entry["trajectory_sha256"]
        if (folder / "complete.json").exists():
            assert resume, f"{folder} already collected; use --resume"
            reports.append(inspect_episode(folder))
            continue
        if (folder / "manifest.json").exists():
            assert resume, (
                f"{folder} is incomplete; use --resume to quarantine and rerender"
            )
            quarantine = batch / "incomplete" / f"{folder.name}_{time.time_ns()}"
            quarantine.parent.mkdir(exist_ok=True)
            folder.rename(quarantine)
            folder.mkdir()
            for name in ("trajectory.npz", "trajectory.json"):
                shutil.copyfile(quarantine / name, folder / name)
        tr = Trajectory.read(folder / "trajectory.npz")
        place(tr.sample(np.array([0.0]))["T_world_camera_optical"][0])
        for _ in range(16):
            sensor.render_view(sim.render)
        manifest = {
            "schema": "synthetic_camera_episode_v1",
            **entry,
            "task": batch_info["task"],
            "camera": camera,
            "geometry": batch_info["geometry"],
            "radius_m": entry["clearance_radius_with_margin_m"],
            "scene": batch_info["scene"],
            "composite_sha256": batch_info["composite_sha256"],
            "generation_source": batch_info["source"],
            "execution_source": source_provenance(),
            "runtime": runtime,
            "gpu": gpu,
            "executor": "kinematic_camera",
            "world_frame": "nighttime_net_world",
            "rig_frame": "FLU",
            "camera_frame": "RDF",
            "quaternion": "Hamilton wxyz",
            "timing": "integer simulation ticks; blocking image writes; no wall-clock pacing",
            "render_settings": dict(
                stage.GetRootLayer().customLayerData.get("renderSettings", {})
            ),
            "warmup_renders": 16,
            "motion_blur": False,
            "mount_translation_m": [0.0, 0.0, 0.0],
        }
        recorder = Recording(folder, manifest)
        count = round(tr.duration * state_hz) + 1
        try:
            for begin in range(0, count, 1024):
                ticks = np.arange(begin, min(count, begin + 1024))
                samples = tr.sample(ticks / state_hz)
                for j, tick in enumerate(ticks):
                    assert app.is_running(), "cancelled"
                    sample = {key: value[j].copy() for key, value in samples.items()}
                    sample.update(
                        tick=int(tick),
                        t_wall=time.monotonic(),
                        completed_passages=sum(
                            event["exit_t_sim"] <= tick / state_hz
                            for event in entry["events"]
                        ),
                    )
                    pose = sample["T_world_camera_optical"]
                    place(pose)
                    if tick % stride == 0:
                        started = time.monotonic()
                        rgb = sensor.capture_rgb(sim.render).copy()
                        actual = sensor.optical_pose()
                        assert np.allclose(actual, pose, atol=1e-3, rtol=0), (
                            f"state_render_mismatch: {actual.tolist()} != {pose.tolist()}"
                        )
                        frame_id = int(tick // stride)
                        recorder.enqueue(
                            rgb,
                            {
                                "frame_id": frame_id,
                                "tick": int(tick),
                                "t_sim": float(tick / state_hz),
                                "t_wall": time.monotonic(),
                                "T_world_camera_optical": actual.tolist(),
                                "capture_duration_s": time.monotonic() - started,
                                "image": f"images/{frame_id:08d}.png",
                                "calibration": "manifest.json#/camera",
                            },
                        )
                    recorder.sample(sample)
            summary = recorder.close("success")
            summary["peak_rss_mib"] = (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            )
            dump_json(folder / "summary.json", summary)
            reports.append(complete_episode(folder))
            print("SYNTHETIC_EPISODE_COMPLETE", folder, flush=True)
        except BaseException as exc:
            recorder.close(
                "cancelled" if isinstance(exc, KeyboardInterrupt) else "recording_error"
            )
            dump_json(folder / "failure.json", {"error": repr(exc)})
            raise
    dump_json(batch / "collection.json", reports)
    preview(batch)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--task", type=Path, required=True)
    gen.add_argument("--output", type=Path, required=True)
    video = sub.add_parser("video")
    video.add_argument("--episode", type=Path, required=True)
    video.add_argument("--output", type=Path, required=True)
    labels = sub.add_parser("annotations")
    labels.add_argument("--episode", type=Path, required=True)
    labels.add_argument("--labels", type=Path, required=True)
    for name in ("preview", "collect", "inspect"):
        p = sub.add_parser(name)
        p.add_argument("--batch", type=Path, required=True)
        if name == "collect":
            p.add_argument("--headless", action="store_true")
            p.add_argument("--resume", action="store_true")
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
            p.add_argument("--run-token", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.command in ("video", "annotations"):
        report = inspect_episode(args.episode)
        manifest = json.loads((args.episode / "manifest.json").read_text())
        if args.command == "annotations":
            validate_annotations(args.labels, manifest, report["samples"] - 1)
            print("Annotations valid")
        else:
            assert not args.output.exists(), "Review video already exists"
            args.output.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-n",
                    "-framerate",
                    str(manifest["camera"]["capture_hz"]),
                    "-i",
                    str(args.episode / "images/%08d.png"),
                    "-c:v",
                    "libx264",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    str(args.output),
                ],
                check=True,
            )
            print(args.output)
        return 0
    if args.command == "generate":
        manifest = generate(args.task, args.output)
        print(json.dumps(manifest["diversity"]))
        return int(bool(manifest["failures"]))
    if args.command == "preview":
        print(preview(args.batch))
    elif args.command == "collect":
        if args.worker:
            collect(
                args.batch.resolve(),
                args.headless,
                args.resume,
                args.limit,
                args.run_token,
            )
        else:
            # Kit shutdown can report zero even after an exception. A fresh token
            # confirms this invocation finished, including integrity-checked resume.
            token = str(uuid4())
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "drone_vla.synthetic",
                    *sys.argv[1:],
                    "--worker",
                    "--run-token",
                    token,
                ]
            )

            def stop(signum: int, frame: object) -> None:
                process.send_signal(signum)

            previous = {
                sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)
            }
            try:
                status = process.wait()
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
            marker = args.batch / "collection_complete.json"
            if status or not marker.exists():
                return status or 1
            return int(json.loads(marker.read_text())["run_token"] != token)
    else:
        manifest = json.loads((args.batch / "batch_manifest.json").read_text())
        results = [
            inspect_episode(args.batch / item["folder"])
            for item in manifest["episodes"]
        ]
        dump_json(args.batch / "inspection.json", results)
        preview(args.batch)
        print(
            json.dumps(
                {"valid": all(r["valid"] for r in results), "episodes": len(results)}
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
