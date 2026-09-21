"""Isaac/PhysX plant driven by Betaflight SITL in the installed Isaac interpreter."""

import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from control.geometric import TrackReference

from flightstack_sim.flight import configuration
from flightstack_sim.runner import arguments, run
from flightstack_sim.scoring import Course
from flightstack_sim.world import load_world


def main() -> int:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.set_defaults(output=Path("runs/sim/isaac"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--hold", action="store_true", help="Keep the final scene visible after disarming")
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
        completed = subprocess.run(
            [sys.executable, "-m", "flightstack_sim.isaac", "--worker", *sys.argv[1:]], check=False
        )
        report = args.output / "flight.json"
        if completed.returncode or not report.is_file() or report.stat().st_mtime_ns < started:
            return completed.returncode or 1
        return 0 if json.loads(report.read_text())["passed"] else 1
    launcher = AppLauncher(args)
    from flightstack_sim.camera import Cameras
    from flightstack_sim.physx import PhysxPlant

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
            course=Course.read(track_file),
            device=args.device,
            gate_asset=world.gate_asset,
            light_intensity=world.light_intensity,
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
        plant.physics_step_origin = plant.sim.get_physics_step_count()
        cameras.initialize()
        # Exercise free flight and pad contact before declaring sensor streams
        # ready. Contact kernels first appear after the body settles on the pad.
        for step in range(max(400, round(1.0 / args.dt))):
            plant.step(np.zeros(4))
            if step % 20 == 0:
                cameras.capture(plant, 0.0, plant.sim.render)
        plant.reset_fixture()
        plant.sim.set_camera_view(eye=tuple(plant.p + [-0.8, -0.9, 0.5]), target=tuple(plant.p))
        cameras.capture(plant, 0.0, plant.sim.render)

        def observe(stamp: float) -> None:
            cameras.capture(plant, stamp, plant.sim.render)

        status = run(args, plant, "isaac_betaflight", observe)
        while args.hold and launcher.app.is_running():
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
