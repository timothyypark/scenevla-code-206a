"""Shared Betaflight flight loop for numerical and Isaac rigid bodies."""

import argparse
import json
import signal
import time
from collections.abc import Callable
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from betaflight_control.rc_mapper import RcMapper
from bf_sitl import runtime
from control.geometric import GeometricController, TrackReference
from control.safety import Readiness
from sim.transport import COMMAND_PORT, IDLE, STATE_PORT, Commands, Datagram

from flightstack_sim.firmware import Firmware
from flightstack_sim.flight import SCENARIOS, Observations, configuration
from flightstack_sim.numeric import NumericPlant
from flightstack_sim.report import write_viewer
from flightstack_sim.scoring import Course, score
from flightstack_sim.world import load_world


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--world-config", type=Path, default=Path("config/sim/archer_b2_costa_mesa.yaml"))
    parser.add_argument("--output", type=Path, default=Path("runs/sim/numeric"))
    parser.add_argument("--firmware", type=Path, default=runtime.elf())
    parser.add_argument("--attach", action="store_true", help="Use an already running, disarmed local SITL")
    parser.add_argument("--controller", choices=["geometric", "ros"], default="geometric")
    parser.add_argument("--scenario", choices=["nominal", "state_noise"], default="nominal")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--duration", type=float, default=180)
    parser.add_argument("--dt", type=float, default=0.0025)
    parser.add_argument("--task", choices=["track", "hover"], default="track")
    parser.add_argument("--startup-timeout", type=float, default=60.0)
    parser.add_argument("--armed-idle-seconds", type=float, default=10.0)
    parser.add_argument(
        "--safety-warning-only",
        action="store_true",
        help="Warn on simulation runtime faults without automatic disarm",
    )


def run(
    args: argparse.Namespace,
    plant: NumericPlant,
    backend: str,
    observe: Callable[[float], None] = lambda stamp: None,
) -> int:
    assert np.isfinite(args.duration) and args.duration > 0
    assert 0 < args.dt <= 0.01
    args.output.mkdir(parents=True, exist_ok=True)
    hardware = args.root / "calibrations/aigp_drone691460/dynamics/archer_b2_hw.yaml"
    world = load_world(args.root, args.world_config)
    track_file = world.gate_map
    cfg, mapper_cfg, _, track_cfg = configuration(args.root, hardware)
    track = TrackReference(track_file, track_cfg)
    controller, mapper = GeometricController(cfg), RcMapper(mapper_cfg)
    observer = Observations(SCENARIOS[args.scenario], cfg.dt, args.seed, plant.state())
    from control.geometric import Setpoint

    hover = Setpoint(position=track.start.copy(), velocity=np.zeros(3), yaw=track.start_yaw)
    log: dict[str, list] = {
        k: [] for k in ("t", "position", "orientation", "estimate", "reference", "motors", "rc")
    }
    result = {"passed": False, "backend": backend, "error": "", "controller_source": args.controller}
    ipc = Datagram(COMMAND_PORT, STATE_PORT)
    incoming = Commands()
    firmware = Firmware(
        args.firmware, args.output / "sitl", args.attach, warning_only=args.safety_warning_only
    )
    stopped = False

    def stop(signum: int, frame: object) -> None:
        nonlocal stopped
        stopped = True

    previous_signals = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    started = time.monotonic()
    ticks, control_tick, active_ticks = 0, 0, 0
    maximum_gap = 0.0
    preflight = Readiness()
    armed_at: float | None = None
    armed_idle_actual_s: float | None = None
    commanded_stops = 0
    warned_at = float("-inf")
    try:
        with firmware:
            boot = previous = time.monotonic()
            next_status = 0.0
            next_observe_wall, next_observe_stamp = 0.0, 0.0
            released = False
            frame = IDLE.copy()
            reference = hover
            while not stopped and plant.t < args.duration:
                now = time.monotonic()
                maximum_gap = max(maximum_gap, now - previous)
                previous = now
                stamp = ticks * args.dt
                state = plant.state()
                # GUI/PhysX can run slower than real time. Capture fresh images
                # at least every 100 ms of wall time while preserving their
                # actual simulation stamps; never replay a stale frame.
                if now >= next_observe_wall or stamp >= next_observe_stamp:
                    observe(stamp)
                    # Schedule from completion: a >100 ms GUI frame must not
                    # trigger another render on every physics step thereafter.
                    next_observe_wall, next_observe_stamp = (time.monotonic() + 0.1, stamp + 0.1)
                # Sensors have an advancing boot clock while an explicit starting
                # fixture supports the vehicle. Physics starts only after arming.
                motors = firmware.exchange(state, plant.specific_force)
                if now >= next_status:
                    next_status = now + 0.1
                    firmware.status()
                message = ipc.receive()
                if message:
                    incoming.update(message["rc"], now)
                if args.controller == "ros":
                    stale = now - incoming.received_at > incoming.timeout
                    if args.safety_warning_only and (released or armed_at is not None) and stale:
                        frame = incoming.frame.copy()
                        if now - warned_at >= 1.0:
                            print(
                                "[sim] WARNING: external RC stale; retaining last command as requested",
                                flush=True,
                            )
                            warned_at = now
                    else:
                        frame = incoming.current(now)
                elif not firmware.armed:
                    healthy = firmware.received and now - boot > 2 and not firmware.flags
                    if preflight.update(now, set() if healthy else {"waiting for firmware and sensors"}):
                        frame[4] = 1800
                if firmware.armed and armed_at is None:
                    armed_at = now
                    print(f"[sim] armed; holding landing pad for {args.armed_idle_seconds:g} s", flush=True)
                idle_complete = armed_at is not None and now - armed_at >= args.armed_idle_seconds
                ready = idle_complete and (args.controller == "geometric" or frame[2] > 1050)
                if firmware.armed and ready and not released:
                    released = True
                    assert armed_at is not None
                    armed_idle_actual_s = now - armed_at
                    print(f"[sim] {backend}: Betaflight armed; releasing the starting fixture", flush=True)
                if armed_at is not None and not firmware.armed:
                    phase = "flight" if released else "armed idle"
                    if args.controller == "ros" and not stale and frame[4] < 1600:
                        commanded_stops += 1
                        armed_at = None
                        print("[sim] requested disarm; waiting for the next Fly command", flush=True)
                    elif not args.safety_warning_only:
                        raise RuntimeError(f"Betaflight disarmed during {phase}: {firmware.flags}")
                    elif now - warned_at >= 1.0:
                        print(
                            f"[sim] WARNING: firmware disarmed during {phase}: {firmware.flags}", flush=True
                        )
                        warned_at = now
                # Interactive ROS sessions wait for the operator indefinitely.
                if args.controller == "geometric" and now - boot > args.startup_timeout and not released:
                    if not args.safety_warning_only:
                        raise RuntimeError(f"SITL arming blocked: {firmware.flags}")
                    if now - warned_at >= 1.0:
                        print(f"[sim] Waiting for startup readiness: {firmware.flags}", flush=True)
                        warned_at = now
                estimate = observer.sample(state) if ticks >= control_tick else state
                if ticks >= control_tick:
                    control_tick = ticks + max(1, round(cfg.dt / args.dt))
                    try:
                        reference = (
                            track.sample(
                                estimate, state.stamp, enforce_progress_timeout=not args.safety_warning_only
                            )
                            if args.task == "track"
                            else hover
                        )
                    except ValueError as exc:
                        if not args.safety_warning_only:
                            raise
                        if now - warned_at >= 1.0:
                            print(f"[sim] WARNING: reference progress: {exc}", flush=True)
                            warned_at = now
                    if released and args.controller == "geometric":
                        command = controller.compute_command(estimate, reference)
                        frame[:4] = mapper.map_command(command.collective_thrust, command.body_rates)[:4]
                    if released:
                        for key, value in zip(
                            log,
                            (
                                state.stamp,
                                state.position,
                                state.orientation,
                                estimate.position,
                                reference.position,
                                motors,
                                frame.copy(),
                            ),
                            strict=True,
                        ):
                            log[key].append(value)
                # Sensor transport follows physics, not the slower controller.
                # Several render pauses can fit between control ticks and otherwise
                # starve the ROS IMU/state stream past its wall-time watchdog.
                ipc.send(
                    {
                        "stamp": stamp,
                        "position": state.position.tolist(),
                        "velocity": state.velocity.tolist(),
                        "orientation": state.orientation.tolist(),
                        "rates": state.body_rates.tolist(),
                        "specific_force": plant.specific_force.tolist(),
                        "motors": motors.tolist(),
                        "armed": firmware.armed,
                        "arming_flags": firmware.flags,
                        "bf_altitude_m": firmware.altitude_m,
                        "bf_altitude_sequence": firmware.altitude_sequence,
                        "backend": backend,
                        "reference": reference.position.tolist(),
                        "released": released,
                    }
                )
                firmware.commands.touch(frame)
                if released:
                    assert firmware.received > 0, "No Betaflight motor output"
                    plant.step(motors)
                    active_ticks += 1
                    assert np.isfinite(plant.state().to_vector()).all(), "Nonfinite plant state"
                    in_envelope = (
                        plant.p[2] > 0.20 and np.linalg.norm(plant.p) < 100 and np.linalg.norm(plant.w) < 25
                    )
                    if not in_envelope:
                        if not args.safety_warning_only:
                            raise AssertionError("Plant left its altitude/rate/position envelope")
                        if now - warned_at >= 1.0:
                            print("[sim] WARNING: plant left its altitude/rate/position envelope", flush=True)
                            warned_at = now
                    if args.task == "track" and track.finished:
                        break
                ticks += 1
                # Upstream SITL estimates its clock rate from packet arrival
                # gaps. Catch-up bursts can accelerate that clock enough to
                # trigger RX failsafe despite a healthy wall-time RC stream.
                time.sleep(max(0, args.dt - (time.monotonic() - now)))
    except Exception as exc:
        result["error"] = repr(exc)
    finally:
        ipc.close()
        for sig, handler in previous_signals.items():
            signal.signal(sig, handler)
    traces = {key: np.asarray(value, dtype=float) for key, value in log.items()}
    if len(traces["t"]) >= 2:
        result.update(score(Course.read(track_file), traces["t"], traces["position"]))
        result["passed"] = bool(result["passed"] and not result["error"])
        if args.task == "hover":
            result["hover_max_error_m"] = float(
                np.linalg.norm(traces["position"] - hover.position, axis=1).max()
            )
            result["passed"] = bool(
                not result["error"] and plant.t >= args.duration and result["hover_max_error_m"] < 1.0
            )
        result.update(
            {
                "duration_s": float(traces["t"][-1]),
                "scenario": asdict(SCENARIOS[args.scenario]),
                "seed": args.seed,
            }
        )
        np.savez_compressed(args.output / "flight.npz", allow_pickle=False, **traces)
        write_viewer(args.output / "flight.html", result, traces, Course.read(track_file))
    result.update(
        {
            "armed_idle_required_s": args.armed_idle_seconds,
            "armed_idle_actual_s": armed_idle_actual_s,
            "commanded_stops": commanded_stops,
            "disarmed_at_exit": firmware.disarmed_at_exit,
            "motor_packets": firmware.received,
            "rc_packets": firmware.rc_packets,
            "maximum_rc_gap_s": firmware.rc_max_gap,
            "hardware_sha256": sha256(hardware.read_bytes()).hexdigest(),
            "firmware_sha256": sha256(args.firmware.read_bytes()).hexdigest()
            if args.firmware.is_file()
            else "",
            "physics_steps": active_ticks,
            "maximum_loop_gap_s": maximum_gap,
            "wall_duration_s": time.monotonic() - started,
            "timing_validated": False,
            "safety_warning_only": args.safety_warning_only,
            "firmware_timebase": (
                "external_firmware_timebase_unverified"
                if args.attach
                else "monotonic_wall_clock_with_held_sensor_samples"
            ),
            "interrupted": stopped,
            "task": args.task,
            "world_config": str(world.config),
            "drone_type": world.drone_type,
            "gate_map": str(track_file),
            "gate_map_sha256": sha256(track_file.read_bytes()).hexdigest(),
            "scope": "Betaflight 4.4.3 PID/mixer motor outputs drive the selected rigid-body plant. "
            "Asynchronous firmware clock; no lockstep timing proof. Affine thrust, drag, motor lag and "
            "delivered torque are priors. Standalone geometric mode uses synthetic state, not VIO.",
        }
    )
    result["passed"] = bool(result["passed"] and firmware.disarmed_at_exit and not stopped)
    (args.output / "flight.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    clean_shutdown = stopped and not result["error"] and firmware.disarmed_at_exit
    return 0 if result["passed"] or clean_shutdown else 1
