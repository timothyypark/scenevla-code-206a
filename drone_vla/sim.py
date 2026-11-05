"""Isaac Sim 5.1 splat preview and manual Betaflight flight sessions."""

import argparse
import json
import sys
import time
import traceback
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from drone_vla.scene import Scene


def main() -> int:
    if "--keyboard" in sys.argv:
        from drone_vla.teleop import main as keyboard

        keyboard()
        return 0
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene", type=Path, default=Path("configs/vla/nighttime_net.json")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/vla") / time.strftime("%Y%m%d_%H%M%S"),
    )
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--debug-collisions", action="store_true")
    parser.add_argument("--validate-physics", action="store_true")
    parser.add_argument("--smoke-seconds", type=float, default=0)
    parser.add_argument("--dt", type=float, default=0.0025)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.worker:
        from flightstack_sim.isaac import wait_for_worker

        started = time.time_ns()
        status = wait_for_worker(
            [
                sys.executable,
                "-m",
                "drone_vla.sim",
                "--worker",
                *sys.argv[1:],
                "--output",
                str(args.output),
            ]
        )
        completed = args.output / "complete.json"
        if status or not completed.is_file() or completed.stat().st_mtime_ns < started:
            return status or 1
        return int(bool(json.loads(completed.read_text()).get("error")))
    args.enable_cameras = True
    launcher = AppLauncher(args)
    import omni.usd
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from omni.kit.viewport.utility import get_active_viewport

    from flightstack_sim.camera import OnboardCamera
    from flightstack_sim.physx import PhysxPlant

    scene = Scene.read(args.scene)
    root = Path(__file__).resolve().parents[1]
    try:
        plant = PhysxPlant(
            root / "hardware/archer_b2.yaml",
            args.dt,
            np.array(scene.settings["spawn_position_m"], dtype=float),
            scene.settings["spawn_yaw_rad"],
            build_scene=partial(scene.compose, args.debug_collisions),
            device=args.device,
        )
        cameras = OnboardCamera(root, args.output, args.device)
        contacts = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/Drone/body", update_period=0, history_length=1
            )
        )
        plant.sim.reset()
        plant.reset_fixture()
        cameras.initialize()
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.camera_path = cameras.arducam.cfg.prim_path
        for _ in range(10):
            plant.sim.render()
        import cv2

        rgb = cameras.capture_rgb(plant.sim.render)
        assert cv2.imwrite(
            str(args.output / "camera.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        )
        context: Any = omni.usd.get_context()
        context.get_stage().GetRootLayer().Export(
            str((args.output / "composed.usda").resolve())
        )
        print("VLA_SCENE_READY", args.output, flush=True)
        if args.validate_physics:
            from drone_vla.validation import capture_views, physics_checks

            checks = physics_checks(plant, contacts, scene)
            (args.output / "physics_checks.json").write_text(
                json.dumps(checks, indent=2)
            )
            capture_views(plant, cameras, args.output, scene)
        if args.preview:
            start = time.monotonic()
            while launcher.app.is_running() and (
                not args.smoke_seconds or time.monotonic() - start < args.smoke_seconds
            ):
                plant.sim.render()
            result = {"preview": True, "error": ""}
        else:
            from drone_vla.session import run

            result = run(
                scene,
                plant,
                cameras,
                contacts,
                args.output,
                launcher.app,
                args.smoke_seconds,
            )
            (args.output / "session.json").write_text(json.dumps(result, indent=2))
        (args.output / "complete.json").write_text(json.dumps(result, indent=2))
    except Exception:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close(wait_for_replicator=False, skip_cleanup=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
