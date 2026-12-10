"""Fly one nighttime waypoint episode with independent inference and flight clocks."""

import argparse
import json
import math
import signal
import sys
import time
import traceback
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from betaflight_control.rc_mapper import RcMapper
from control.geometric import GeometricController, Setpoint

from drone_vla.inference_schedule import InferenceSchedule
from drone_vla.policy_worker import PolicyWorker
from drone_vla.ros_controller import RosController
from drone_vla.scene import Scene
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import dump_json
from drone_vla.trajectory_validation import Geometry
from drone_vla.waypoint_execution import CONTROL_DT, Executor
from drone_vla.waypoint_policy import policy_arguments, policy_model
from flightstack_sim.clocked_firmware import ClockedFirmware
from flightstack_sim.flight import SCENARIOS, Observations, configuration
from flightstack_sim.numeric import NumericPlant

HARDWARE = Path("hardware/archer_b2.yaml")
STACK = Path("external/flightstack")
BINARY = Path("outputs/waypoint_tools/betaflight/obj/main/betaflight_SITL.elf")
DEFAULT_INSTRUCTION = "Fly through the lower opening of the first stacked PVC gate."


def isaac_scene(
    scene: Scene, start: np.ndarray, pitch: float
) -> tuple[NumericPlant, Callable[[], np.ndarray], Callable[[], bool]]:
    import omni.usd
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from pxr import Gf, UsdGeom
    from scipy.spatial.transform import Rotation

    from drone_vla.flight_render import configure_rendering
    from drone_vla.trajectory import OPTICAL_TO_RIG
    from flightstack_sim.camera import RGBCamera
    from flightstack_sim.physx import PhysxPlant

    plant = PhysxPlant(
        HARDWARE, 0.0025, start[:3], start[3], build_scene=scene.compose, device="cpu"
    )
    configure_rendering()
    context: Any = (
        omni.usd.get_context()
    )  # Isaac exposes get_stage through a Kit extension.
    stage = context.get_stage()
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Drone")).MakeInvisible()
    path = "/World/Drone/body/WaypointCamera"
    camera = UsdGeom.Camera.Define(stage, path)
    mount = np.eye(4)
    mount[:3, :3] = (
        Rotation.from_euler("y", -pitch, degrees=True).as_matrix() @ OPTICAL_TO_RIG
    )
    camera.AddTransformOp().Set(
        Gf.Matrix4d((mount @ np.diag([1, -1, -1, 1])).T.tolist())
    )
    camera.CreateFocalLengthAttr(20.0)
    camera.CreateHorizontalApertureAttr(40.0)
    camera.CreateVerticalApertureAttr(22.5)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.03, 200))
    sensor = RGBCamera(
        path, 640, 360, np.array([[320, 0, 320], [0, 320, 180], [0, 0, 1]]), "cpu"
    )
    contacts = ContactSensor(
        ContactSensorCfg(prim_path="/World/Drone/body", update_period=0)
    )
    plant.sim.reset()
    plant.reset_fixture()
    sensor.initialize()
    for _ in range(10):
        sensor.render_view(plant.sim.render)

    def capture() -> np.ndarray:
        rgb = sensor.capture_rgb(plant.sim.render).copy()
        pose = sensor.optical_pose()
        assert np.allclose(pose[:3, 3], plant.p, atol=1e-3)
        assert np.allclose(
            pose[:3, :3], plant.rotation.as_matrix() @ mount[:3, :3], atol=1e-3
        )
        return rgb

    def contact() -> bool:
        contacts.update(CONTROL_DT)
        forces = contacts.data.net_forces_w
        assert forces is not None
        return bool(forces.abs().max().item() > 0.01)

    return plant, capture, contact


def episode(
    args: argparse.Namespace, resources: ExitStack, worker: PolicyWorker
) -> dict:
    scene = Scene.read(
        args.scene,
        args.gate_layout,
    )
    geometry = Geometry.from_scene(scene)
    assert scene.gates is not None
    provenance = {
        "hardware_sha256": digest(HARDWARE),
        "scene_sha256": digest(scene.path),
        "layout_sha256": scene.gates.digest,
        "composite_sha256": digest(scene.composite),
    }
    if args.backend != "recorded":
        manifest = json.loads((args.release / "release.json").read_text())
        configs = (
            [manifest["provenance"]]
            if "provenance" in manifest
            else [e["provenance"] for e in manifest["episodes"]]
        )
        assert configs and all(
            all(c[k] == v for k, v in provenance.items()) for c in configs
        ), "The model release and simulated course use different geometry or hardware"
    fixture = json.loads(args.recording.read_text())
    recording = np.asarray(fixture["world_xyz_yaw"])
    start = recording[0] if args.start is None else np.asarray(args.start)
    if args.plant == "isaac":
        plant, capture, contact = isaac_scene(scene, start, args.camera_pitch)
    else:
        assert args.backend == "recorded", "Use Isaac to generate model RGB"
        plant = NumericPlant(HARDWARE, start[:3], start[3], 0.0025)

        # The recorded predictor consumes only pose; never use placeholder pixels for a model.
        def capture() -> np.ndarray:
            return np.zeros((224, 224, 3), dtype=np.uint8)

        def contact() -> bool:
            return False

    config, mapper_config, _, _ = configuration(STACK, HARDWARE)
    controller, mapper = GeometricController(config), RcMapper(mapper_config)
    observer = Observations(
        SCENARIOS["nominal" if args.feedback == "external" else args.feedback],
        CONTROL_DT,
        args.seed,
        plant.state(),
    )
    radius = (
        np.linalg.norm(
            yaml.safe_load(HARDWARE.read_text())["physical"]["collision_envelope_m"]
        )
        / 2
    )
    executor = Executor(start, geometry, float(radius), args.waypoint_time_scale)
    # Keep the drift continuous across waypoint handoffs. Only the controller's
    # synthetic measurement changes. The camera follows the actual rigid body.
    drift_amplitude = args.hover_drift * np.array([1.0, 1.0, 0.35])
    drift_frequency = np.array([0.45, 0.37, 0.31])
    phases = np.random.default_rng(args.seed).uniform(-np.pi, np.pi, 3)
    fc = resources.enter_context(
        ClockedFirmware.open(BINARY, args.output / "sitl", args.port_offset)
    )
    fc.prepare(plant)
    resources.callback(lambda: fc.disarm(plant) if fc.armed else None)
    run_id = uuid.uuid4().hex
    trace: list[dict] = []
    schedule = InferenceSchedule(
        executor,
        worker,
        run_id,
        args.instruction,
        args.mode,
        args.timeout,
        (len(recording) - 1) * fixture["step_s"]
        if args.backend == "recorded"
        else float("inf"),
        args.min_query_period,
    )
    reason = "duration"
    collision = False
    last_position = plant.p.copy()
    ros = (
        resources.enter_context(RosController.open(args))
        if args.controller == "ros"
        else None
    )
    if ros:
        # Populate /clock, IMU, FC status and references while the fixture supports the drone.
        # External estimators have sole ownership of /state/vehicle in external mode.
        deadline = time.monotonic() + args.startup_timeout
        count = 0
        while True:
            image = capture() if args.plant == "isaac" and count % 3 == 0 else None
            reply = ros.command(
                fc.ticks / 8000,
                plant,
                plant.state(),
                executor.sample(0),
                fc.armed,
                image,
            )
            if reply["released"]:
                break
            assert time.monotonic() < deadline, (
                "ROS startup timed out; see ros.log and estimator readiness"
            )
            fc.control_cycle(
                plant, [1500, 1500, 1000, 1500, 1800, 1000, 1000, 1000], flying=False
            )
            count += 1
    start_wall = time.monotonic()
    try:
        while plant.t < args.duration:
            now = plant.t
            estimate = observer.sample(plant.state())
            if args.feedback != "external":
                phase = phases + now * drift_frequency
                estimate = replace(
                    estimate,
                    position=estimate.position + drift_amplitude * np.sin(phase),
                    velocity=estimate.velocity
                    + drift_amplitude * drift_frequency * np.cos(phase),
                )
            # The model always receives exposure-time simulated mocap, as in training.
            # The controller may use a separately delayed/noisy state or ROS localization.
            actual = plant.state()
            pose = np.r_[actual.position, actual.orientation]
            outcome = schedule.tick(
                now, pose, float(np.linalg.norm(estimate.velocity)), capture
            )
            if outcome:
                reason = outcome
                break
            ref = executor.sample(now)
            controller_pose = np.r_[estimate.position, estimate.orientation].tolist()
            if ros:
                rgb = (
                    capture() if args.plant == "isaac" and len(trace) % 3 == 0 else None
                )
                reply = ros.command(
                    fc.ticks / 8000, plant, estimate, ref, fc.armed, rgb
                )
                assert reply["released"], (
                    f"ROS controller lost flight authority: {reply['flight_state']}"
                )
                rc = reply["rc"]
                controller_pose = reply["estimate"]
            else:
                setpoint = Setpoint(ref.pose[:3], ref.velocity[:3], float(ref.pose[3]))
                cmd = controller.compute_command(estimate, setpoint)
                assert cmd.valid
                rc = mapper.map_command(cmd.collective_thrust, cmd.body_rates)
            assert fc.armed, f"Firmware disarmed during flight: {fc.flags}"
            plant.disturbance_world = (
                args.wind
                * np.sin(phases + now * np.array([0.7, 0.91, 0.49]))
                * [1, 1, 0.25]
            )
            trace.append(
                {
                    "t": now,
                    "p": plant.p.tolist(),
                    "q": plant.state().orientation.tolist(),
                    "estimate": controller_pose,
                    "ref": ref.pose.tolist(),
                    "v": plant.v.tolist(),
                    "rc": rc[:4],
                    "motors": fc.motors.tolist(),
                    "holding": bool(now >= executor.end),
                }
            )
            fc.control_cycle(plant, [*rc[:4], 1800, 1000, 1000, 1000], flying=True)
            if contact() or not geometry.clear(last_position, plant.p, float(radius)):
                collision = True
                reason = "contact or clearance violation"
                break
            last_position = plant.p.copy()
    finally:
        fc.disarm(plant)
        dump_json(args.output / "trace.json", trace)
        dump_json(args.output / "decisions.json", schedule.events)
    positions = np.array([row["p"] for row in trace] + [plant.p.tolist()])
    stamps = np.array([row["t"] for row in trace] + [plant.t])
    expected = [
        {**row, "id": f"gate-{i}"} for i, row in enumerate(fixture["expected_passages"])
    ]
    passages = []
    scoring_error = ""
    if args.instruction == DEFAULT_INSTRUCTION and len(trace):
        try:
            passages = geometry.score(positions, stamps, expected, float(radius))
        except AssertionError as exc:
            scoring_error = str(exc)
    errors = np.asarray(
        [np.linalg.norm(np.array(row["p"]) - row["ref"][:3]) for row in trace]
    )
    hover = errors[[row["holding"] for row in trace]] if trace else np.array([])
    accepted = sum(e["status"] == "accepted" for e in schedule.events)
    execution_passed = bool(
        accepted
        and not collision
        and reason in ("recording complete", "duration")
        and (args.backend != "recorded" or reason == "recording complete")
    )
    task_success = None
    if args.instruction == DEFAULT_INSTRUCTION:
        task_success = bool(passages and not scoring_error and not collision)
    return {
        "reason": reason,
        "backend": args.backend,
        **({"codex_prompt": args.codex_prompt} if args.backend == "codex" else {}),
        "model": policy_model(args) or None,
        "checkpoint": str(args.checkpoint) if args.backend == "openvla" else None,
        "provenance": provenance,
        "mode": args.mode,
        "plant": args.plant,
        "seed": args.seed,
        "instruction": args.instruction,
        "feedback": args.feedback,
        "wind_m_s2": args.wind,
        "hover_drift_m": args.hover_drift if args.feedback != "external" else 0.0,
        "min_query_period_s": args.min_query_period,
        "waypoint_time_scale": args.waypoint_time_scale
        if args.mode != "continuous"
        else 1.0,
        "collision": collision,
        "controller": args.controller,
        "requests": schedule.index,
        "accepted": accepted,
        "simulation_s": plant.t,
        "wall_s": time.monotonic() - start_wall,
        "firmware_ticks": fc.ticks,
        "disarmed": not fc.armed,
        "passages": passages,
        "scoring_error": scoring_error,
        "rms_tracking_m": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
        "max_hover_error_m": float(hover.max()) if len(hover) else None,
        "execution_passed": execution_passed,
        "task_success": task_success,
        "passed": execution_passed and task_success is not False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    policy_arguments(parser)
    parser.add_argument(
        "--scene", type=Path, default=Path("configs/vla/nighttime_net.json")
    )
    parser.add_argument(
        "--gate-layout",
        type=Path,
        default=Path("configs/vla/gate_layouts/nighttime_pvc_practice.yaml"),
    )
    parser.add_argument("plant", choices=("isaac", "numeric"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("hover", "pause", "continuous"), default="hover"
    )
    parser.add_argument(
        "--feedback", choices=("nominal", "state_noise", "external"), default="nominal"
    )
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--start", type=float, nargs=4, metavar=("X", "Y", "Z", "YAW"))
    parser.add_argument("--camera-pitch", type=float, default=0)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument(
        "--wind", type=float, default=0.0, help="Seeded disturbance amplitude in m/s²"
    )
    parser.add_argument(
        "--hover-drift",
        type=float,
        default=0.012,
        help="Peak horizontal synthetic position bias on each axis (m)",
    )
    parser.add_argument(
        "--waypoint-time-scale",
        type=float,
        default=2.0,
        help="Stretch execution time in pause/hover modes; continuous mode uses exposure deadlines",
    )
    parser.add_argument(
        "--min-query-period",
        type=float,
        default=0.0,
        help="Minimum simulated seconds between requests in hold or pause mode, including after an obstructed reply",
    )
    parser.add_argument("--duration", type=float, default=90)
    parser.add_argument("--port-offset", type=int, default=4600)
    parser.add_argument("--controller", choices=("embedded", "ros"))
    parser.add_argument("--startup-timeout", type=float, default=60.0)
    parser.add_argument("--ros-domain", type=int, default=87)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.controller is None:
        args.controller = (
            "ros" if args.plant == "isaac" and args.mode != "pause" else "embedded"
        )
    assert args.controller == "ros" or args.feedback != "external", (
        "External localization requires ROS"
    )
    assert args.mode != "pause" or args.controller == "embedded", (
        "Use embedded clocked control for pause; the stock ROS supervisor uses wall-time watchdogs"
    )
    assert 0 <= args.ros_domain <= 232
    assert (
        args.min_query_period >= 0
        and args.duration > 0
        and args.timeout > 0
        and args.delay >= 0
        and math.isfinite(args.wind)
        and 0 <= args.hover_drift < math.inf
        and 1 <= args.waypoint_time_scale < math.inf
    )
    if args.plant == "isaac" and not args.worker:
        from flightstack_sim.isaac import wait_for_worker

        assert not args.output.exists(), f"Use a fresh output directory: {args.output}"
        rc = wait_for_worker(
            [sys.executable, "-m", "drone_vla.waypoint_sim", *sys.argv[1:], "--worker"]
        )
        report = args.output / "report.json"
        return rc or int(
            not report.exists() or not json.loads(report.read_text())["passed"]
        )
    args.output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as resources:
        if args.plant == "isaac":
            from isaaclab.app import AppLauncher

            app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
            resources.callback(app.close, wait_for_replicator=False, skip_cleanup=True)
            # Kit installs handlers that can exit without unwinding the worker
            # process group. Let Python close the episode and its children first.
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous = signal.signal(sig, signal.default_int_handler)
                resources.callback(signal.signal, sig, previous)
        try:
            worker = resources.enter_context(
                PolicyWorker.start(args, args.output / "requests")
            )
            result = episode(args, resources, worker)
        except Exception as exc:
            traceback.print_exc()
            dump_json(
                args.output / "report.json",
                {"passed": False, "error": f"{type(exc).__name__}: {exc}"},
            )
            raise
        dump_json(args.output / "report.json", result)
        print(json.dumps(result, indent=2), flush=True)
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
