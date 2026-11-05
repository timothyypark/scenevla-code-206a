"""Isaac/PhysX plant driven by Betaflight SITL in the installed Isaac interpreter."""

import argparse
import json
import signal
import subprocess
import sys
import time
import traceback
from functools import partial
from pathlib import Path

import numpy as np
from control.geometric import TrackReference

from flightstack_sim.flight import configuration
from flightstack_sim.runner import arguments, run
from flightstack_sim.scoring import Course
from flightstack_sim.world import load_world


def wait_for_worker(command: list[str]) -> int:
    """Forward shutdown and let the worker unwind firmware resources before exiting."""
    process = subprocess.Popen(command)
    stopping = False

    def stop(signum: int, frame: object) -> None:
        nonlocal stopping
        if not stopping:
            stopping = True
            process.send_signal(signum)

    previous = {
        sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        return process.wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.set_defaults(output=Path("runs/sim/isaac"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--hold",
        action="store_true",
        help="Keep the final scene visible after disarming",
    )
    parser.add_argument("--randomize-background", action="store_true")
    parser.add_argument("--visual-seed", type=int, default=0)
    parser.add_argument("--background-interval-s", type=float, default=2.0)
    parser.add_argument("--record-perception-dataset", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True
    world = load_world(args.root, args.world_config)
    if not args.rendering_mode:
        args.rendering_mode = world.rendering_mode
    if not args.worker:
        # Kit shutdown may replace the exit code. Check only this run's report.
        started = time.time_ns()
        returncode = wait_for_worker(
            [sys.executable, "-m", "flightstack_sim.isaac", "--worker", *sys.argv[1:]]
        )
        report = args.output / "flight.json"
        if returncode or not report.is_file() or report.stat().st_mtime_ns < started:
            return returncode or 1
        result = json.loads(report.read_text())
        clean_shutdown = (
            result["interrupted"] and not result["error"] and result["disarmed_at_exit"]
        )
        return 0 if result["passed"] or clean_shutdown else 1
    launcher = AppLauncher(args)
    from flightstack_sim.camera import Cameras
    from flightstack_sim.physx import PhysxPlant, build_race_scene

    hardware = args.root / "calibrations/aigp_drone691460/dynamics/archer_b2_hw.yaml"
    track_file = world.gate_map
    _, _, _, track_cfg = configuration(args.root, hardware)
    track = TrackReference(track_file, track_cfg)
    try:
        plant = PhysxPlant(
            hardware,
            args.dt,
            track.start,
            track.start_yaw,
            build_scene=partial(
                build_race_scene,
                Course.read(track_file),
                world.gate_asset,
                world.light_intensity,
                track.start,
            ),
            device=args.device,
        )
        cameras = Cameras(args.root, args.output, args.device, world.arducam_uptilt_deg)
        cameras.configure_visuals(
            Course.read(track_file),
            track_file,
            randomize=args.randomize_background,
            seed=args.visual_seed,
            interval=args.background_interval_s,
            record=args.record_perception_dataset,
        )
        # Cameras created after the rigid body need their play initialization.
        plant.sim.reset()
        plant.physics_step_origin = plant.sim.current_time_step_index
        cameras.initialize()
        # Exercise free flight and pad contact before declaring sensor streams
        # ready. Contact kernels first appear after the body settles on the pad.
        for step in range(max(400, round(1.0 / args.dt))):
            plant.step(np.zeros(4))
            if step % 20 == 0:
                cameras.capture(plant, 0.0, plant.sim.render)
        plant.reset_fixture()
        plant.sim.set_camera_view(
            eye=tuple(plant.p + [-0.8, -0.9, 0.5]), target=tuple(plant.p)
        )
        cameras.capture(plant, 0.0, plant.sim.render)

        def observe(stamp: float) -> None:
            cameras.capture(plant, stamp, plant.sim.render)

        status = run(args, plant, "isaac_betaflight", observe)
        interrupted = json.loads((args.output / "flight.json").read_text())[
            "interrupted"
        ]
        while args.hold and not interrupted and launcher.app.is_running():
            plant.sim.render()
            time.sleep(0.05)
        return status
    except Exception:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    raise SystemExit(main())
