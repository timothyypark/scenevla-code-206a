"""Render fixed-rate presentation footage from archived measured poses in Isaac."""

import argparse
import json
import math
import subprocess
import traceback
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from drone_vla.scene import Scene
from drone_vla.trajectory import OPTICAL_TO_RIG

STUDY = Path(__file__).resolve().parent
FPS, WIDTH, HEIGHT = 30, 640, 360
NAMES = {"openvla": "DroneVLN", "codex": "Astra"}
LANDMARKS = Path("outputs/waypoint_validation/ben3ep-display-assets/landmarks.usdz")
MEDIA = STUDY / "replays-30fps"


@dataclass
class Flight:
    slug: str
    backend: str
    instruction: str
    pitch: float
    times: np.ndarray
    poses: np.ndarray
    media: Path = MEDIA

    @classmethod
    def read(cls, archive: ZipFile, group: str, backend: str, trial: dict) -> "Flight":
        prefix = f"{backend}/{group}/{trial['episode']}"
        rows = json.loads(archive.read(prefix + "/trace.json"))
        report = json.loads(archive.read(prefix + "/report.json"))
        return cls.from_trace(backend, trial, rows, report, MEDIA)

    @classmethod
    def from_trace(
        cls, backend: str, trial: dict, rows: list, report: dict, media: Path
    ) -> "Flight":
        assert (
            report["instruction"] == trial["instruction"]
            and report["backend"] == backend
        )
        t = np.array([r["t"] for r in rows])
        assert t[0] == 0 and np.all(np.diff(t) > 0)
        # The trace ends on the final control sample. Hold that measured pose up to disarm.
        end = round(report["simulation_s"], 6)
        assert abs(end - t[-1]) <= 0.021
        times = np.minimum(np.arange(math.ceil(end * FPS) + 1) / FPS, end)
        xyz = np.array([r["p"] for r in rows])
        quat = np.array([r["q"] for r in rows])
        poses = np.tile(np.eye(4), (len(times), 1, 1))
        poses[:, :3, :3] = Slerp(t, Rotation.from_quat(np.roll(quat, -1, axis=1)))(
            times.clip(t[0], t[-1])
        ).as_matrix()
        for j in range(3):
            poses[:, j, 3] = np.interp(times, t, xyz[:, j])
        return cls(
            trial["task"].removesuffix("_continuous"),
            backend,
            trial["instruction"],
            trial["pitch"],
            times,
            poses,
            media,
        )

    def source(self, view: str) -> Path:
        return self.media / self.slug / "sources" / f"{NAMES[self.backend]}-{view}.mp4"


def flights() -> list[Flight]:
    result = []
    with ZipFile(STUDY / "flight-evidence.zip") as z:
        for group in ("original", "validation", "composition"):
            a, b = [
                json.loads(z.read(f"{backend}/{group}/progress.json"))
                for backend in NAMES
            ]
            for x, y in zip(a, b, strict=True):
                assert all(
                    x[k] == y[k]
                    for k in (
                        "task",
                        "episode",
                        "seed",
                        "pitch",
                        "start",
                        "instruction",
                    )
                )
                for backend, trial in zip(NAMES, (x, y), strict=True):
                    result.append(Flight.read(z, group, backend, trial))
    assert len(result) == 18
    return result


def world_floor(stage: Any) -> None:
    from pxr import UsdGeom, UsdLux

    # Separate constant-color meshes keep subpixel grid lines visible in RTX.
    def surface(name: str, rectangles: list[tuple], color: tuple) -> None:
        verts = []
        for x0, y0, x1, y1, z in rectangles:
            verts.extend(((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)))
        mesh = UsdGeom.Mesh.Define(stage, f"/World/DisplayFloor/{name}")
        mesh.CreatePointsAttr(verts)
        mesh.CreateFaceVertexCountsAttr([4] * len(rectangles))
        mesh.CreateFaceVertexIndicesAttr(list(range(len(verts))))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDisplayColorAttr([color])

    surface("Ground", [(-20, -20, 20, 20, -0.016)], (0.095, 0.125, 0.15))
    lines = []
    for v in np.arange(-10, 10.01, 0.5):
        lines.append((v - 0.009, -10, v + 0.009, 10, -0.009))
        lines.append((-10, v - 0.009, 10, v + 0.009, -0.007))
    surface("Grid", lines, (0.23, 0.27, 0.30))
    UsdLux.DomeLight.Define(stage, "/World/DisplayLight").CreateIntensityAttr(600)


def renderer(
    view: str,
) -> tuple[Callable[[np.ndarray], None], Callable[[], np.ndarray]]:
    scene = Scene.read(
        Path("configs/vla/nighttime_net.json"),
        Path("configs/vla/gate_layouts/nighttime_pvc_practice.yaml"),
    )
    return course_renderer(
        view, scene, LANDMARKS, (4.74, 4.74, 5.7), (-0.15, 0.28, 0.89), 653.0
    )


def course_renderer(
    view: str,
    scene: Scene,
    landmarks: Path,
    eye: tuple,
    target: tuple,
    focal_world: float,
) -> tuple[Callable[[np.ndarray], None], Callable[[], np.ndarray]]:
    import omni.usd
    from isaaclab.sim import SimulationCfg, SimulationContext
    from pxr import Gf, UsdGeom

    from drone_vla.flight_render import configure_rendering
    from flightstack_sim.assets import asset_path
    from flightstack_sim.camera import RGBCamera

    sim = SimulationContext(SimulationCfg(device="cpu"))
    ctx: Any = omni.usd.get_context()
    stage = ctx.get_stage()
    if view == "world":
        meta = json.loads(landmarks.with_suffix(".json").read_text())
        original = json.loads(scene.composite.with_suffix(".json").read_text())
        assert (
            meta["sources"] == original["sources"][1:]
            and meta["objects"] == original["objects"]
        )
        scene = replace(
            scene,
            settings={**scene.settings, "composite_asset": str(landmarks.resolve())},
        )
    scene.compose()
    configure_rendering()
    cam = UsdGeom.Camera.Define(stage, "/World/DisplayCamera")
    cam_op = cam.AddTransformOp()
    cam.CreateFocalLengthAttr(20)
    focal = 320.0 if view == "first-person" else focal_world
    cam.CreateHorizontalApertureAttr(20 * WIDTH / focal)
    cam.CreateVerticalApertureAttr(20 * HEIGHT / focal)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.03, 200))
    motion = cam_op
    if view == "world":
        world_floor(stage)
        cam_op.Set(
            Gf.Matrix4d()
            .SetLookAt(
                Gf.Vec3d(*eye),
                Gf.Vec3d(*target),
                Gf.Vec3d(0, 0, 1),
            )
            .GetInverse()
        )
        body = UsdGeom.Xform.Define(stage, "/World/DisplayAirframe")
        motion = body.AddTransformOp()
        model = UsdGeom.Xform.Define(stage, "/World/DisplayAirframe/Model")
        model.GetPrim().GetReferences().AddReference(
            str(asset_path("archer_b2.usda").resolve())
        )
    sensor = RGBCamera(
        "/World/DisplayCamera",
        WIDTH,
        HEIGHT,
        np.array([[focal, 0, WIDTH / 2], [0, focal, HEIGHT / 2], [0, 0, 1]]),
        "cpu",
    )
    sim.reset()
    sensor.initialize()

    def place(pose: np.ndarray) -> None:
        motion.Set(Gf.Matrix4d(pose.T.tolist()))

    def capture() -> np.ndarray:
        return np.ascontiguousarray(sensor.capture_rgb(sim.render))

    return place, capture


def source_video(
    flight: Flight,
    view: str,
    place: Callable[[np.ndarray], None],
    capture: Callable[[], np.ndarray],
) -> None:
    output = flight.source(view)
    if output.exists():
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_suffix(".partial.mp4")
    poses = flight.poses
    if view == "first-person":
        mount = np.eye(4)
        mount[:3, :3] = (
            Rotation.from_euler("y", -flight.pitch, degrees=True).as_matrix()
            @ OPTICAL_TO_RIG
            @ np.diag([1, -1, -1])
        )
        poses = poses @ mount
    place(poses[0])
    for _ in range(16):
        capture()
    title = f"{NAMES[flight.backend]}   /   {view.replace('-', ' ').title()}"
    filt = f"pad=iw:ih+36:0:0:color=0x172027,drawtext=font=DejaVu Sans:text='{title}':fontsize=18:fontcolor=white:x=12:y=h-27"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",  # A previously interrupted encoder may have left the staging file.
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-vf",
        filt,
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(staging),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        assert enc.stdin is not None
        with enc.stdin as pipe:
            for pose in poses:
                place(pose)
                pipe.write(capture().tobytes())
        assert enc.wait() == 0
    staging.replace(output)
    print("SOURCE", flight.slug, title, len(poses), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("view", choices=("first-person", "world"))
    args = p.parse_args()
    todo = [f for f in flights() if not f.source(args.view).exists()]
    if not todo:
        return
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
    try:
        place, capture = renderer(args.view)
        for flight in todo:
            source_video(flight, args.view, place, capture)
    except BaseException:
        # Kit shutdown can terminate the interpreter before it prints a traceback.
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
