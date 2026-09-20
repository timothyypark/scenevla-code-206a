# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Run an exported physical actor through actual local Betaflight lockstep.

This is an airborne sim-to-sim transfer experiment with ideal estimation and
calibrated projection. It cannot establish physical zero-shot transfer.
"""

import argparse
import gc
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from cakeflight_numeric_sim.conventions import rotation_to_wxyz
from scipy.spatial.transform import Rotation

from drone_racer.interfaces.physical_policy_adapter import PhysicalPolicyAdapter
from drone_racer.interfaces.run_sitl_stability import (
    MotorTransport,
    RecordedRCStream,
    encode_fdm,
    hardware_command,
    recording_array,
)
from hardware.archer_b2_profile import ARCHER_B2_HARDWARE as HW
from hardware.archer_b2_profile import BETAFLIGHT_TO_CANONICAL
from hardware.dynamics.fit_motor_response import speed
from hardware.dynamics.native_motor_plant import (
    NativeMotorQuadrotor,
    archer_motor_profile,
    build_native,
)
from hardware.dynamics.physical import rotor_speed_from_command
from hardware.dynamics.physical_collective import collective_motor_fraction
from maps.course import TRACK, PhysicalCourse
from train.rewards import REWARD_CONTRACT, TERM_NAMES, race_reward


class PolicyFlight(threading.Thread):
    def __init__(
        self, args: argparse.Namespace, ports: tuple[int, int], native: Path
    ) -> None:
        super().__init__(daemon=True)
        self.halt = threading.Event()
        self.activate = threading.Event()
        self.done = threading.Event()
        self.error = ""
        self.reason = ""
        self.channels = [1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000]
        self.sim_time = 0.0
        self.duration = args.duration
        self.voltage = args.voltage
        self.ports = ports
        self.course = PhysicalCourse()
        self.course.randomize(
            args.seed,
            args.gate_position_m,
            np.deg2rad(args.gate_yaw_deg),
            args.course_scale_fraction,
        )
        self.adapter = PhysicalPolicyAdapter(
            args.actor,
            args.timing_role,
            args.seed,
            tuple(args.action_noise_std),
            args.duration,
        )
        model = json.loads(args.model.read_text())
        profile = archer_motor_profile()
        if args.domain_randomization:
            assert args.response == "loaded_prior"
            domain = np.random.default_rng(np.random.SeedSequence([args.seed, 2662]))
            self.voltage = float(domain.uniform(22.0, 25.0))
            profile = replace(
                profile,
                mass_kg=float(domain.uniform(1.625, 1.71)),
                thrust_coefficient=float(domain.uniform(7.5e-6, 7.7e-6)),
                torque_coefficient_m=float(domain.uniform(0.012, 0.015)),
                motor_tau_up_s=float(domain.uniform(0.005, 0.008)),
                motor_tau_down_s=float(domain.uniform(0.010, 0.016)),
                horizontal_linear_drag_per_s=float(domain.uniform(0.30, 0.33)),
                roll_pitch_torque_scale=tuple(
                    scale * float(domain.uniform(0.8, 1.2))
                    for scale in profile.roll_pitch_torque_scale
                ),
            )
        if args.response == "observed":
            profile = replace(
                profile,
                motor_tau_up_s=model["tau_up_s"],
                motor_tau_down_s=model["tau_down_s"],
            )
        self.plant = NativeMotorQuadrotor(profile, 0.000125, native)
        self.coefficients = np.asarray(model["coefficients_a_b"])[
            list(BETAFLIGHT_TO_CANONICAL)
        ]
        rng = np.random.default_rng(args.seed)
        if args.start == "handoff":
            position = np.asarray(self.course.contract["robot_init_pos"], dtype=float)
            yaw = np.deg2rad(self.course.contract["robot_init_yaw_deg"])
        else:
            self.course.index = args.gate
            position = (
                self.course.centers[args.gate]
                - 2.5 * self.course.rotations[args.gate, :, 0]
            )
            yaw = self.course.yaws[args.gate]
        if args.jitter:
            position += rng.uniform([-0.3, -0.2, -0.15], [0.3, 0.2, 0.15])
            angles = rng.uniform([-0.05, -0.05, -0.15], [0.05, 0.05, 0.15])
            velocity = rng.uniform(-0.1, 0.1, 3)
        else:
            angles = np.zeros(3)
            velocity = np.zeros(3)
        position[2] += args.height_offset
        rotation = Rotation.from_euler(
            "xyz", [angles[0], angles[1], yaw + angles[2]]
        ).as_matrix()
        self.plant.buffer[:3] = position
        self.plant.buffer[3:6] = velocity
        self.plant.buffer[6:15] = rotation.ravel()
        self.initial_course_index = self.course.index
        self.initial_state = self.root_state()
        rc = torch.full((1, 4), 1500, dtype=torch.long)
        for throttle in range(1100, 1401):
            rc[0, 2] = throttle
            raw = self.adapter.commands.rc_to_raw_setpoint(rc)[:, 3:4]
            command = 0.055 + 0.945 * collective_motor_fraction(raw)
            omega = rotor_speed_from_command(
                command,
                torch.tensor([[self.voltage]]),
                torch.tensor(self.coefficients, dtype=torch.float32),
            )
            if (
                float((omega.square() * profile.thrust_coefficient).sum())
                >= profile.mass_kg * profile.gravity_mps2
            ):
                break
        self.hover_action = np.array([0.0, 0.0, 0.0, 2 * (throttle - 1100) / 300 - 1])
        self.hover_rc = throttle
        self.adapter.reset(self.initial_state, self.hover_action)
        # JIT startup belongs to preflight readiness, before the bounded I/O loop.
        for _ in range(10):
            self.adapter.control(self.initial_state, self.course.corners(position), 0)
        self.adapter.reset(self.initial_state, self.hover_action)
        self.samples = recording_array((round(args.duration / 0.002) + 2, 22))
        self.sample_count = 0
        self.controls = recording_array((round(args.duration / 0.02) + 2, 52))
        self.control_count = 0
        self.rewards = recording_array((len(self.controls),))
        self.reward_terms = recording_array((len(self.controls), len(TERM_NAMES)))
        self.reward_count = 0
        self.terminal_observation = np.zeros(39, dtype=np.float32)
        self.terminal_state = np.zeros(13, dtype=np.float64)
        self.transport = {}
        self.maximum_inference_s = 0.0
        self.latest_command = np.zeros(4)
        self.command_min = np.full(4, np.inf)
        self.command_max = np.full(4, -np.inf)
        self.outside_static_fit = 0
        self.flight_steps = 0

    def root_state(self) -> np.ndarray:
        s = self.plant.state
        rotation = s.rotation_world_body[0].numpy()
        return np.concatenate(
            [
                s.position[0].numpy(),
                rotation_to_wxyz(rotation),
                s.velocity[0].numpy(),
                rotation @ s.body_rate[0].numpy(),
            ]
        )

    def run(self) -> None:
        link = MotorTransport(0, self.ports, lockstep=True)
        count = 0
        active = False
        previous = self.initial_state[:3].copy()
        best_distance = float("inf")
        stall = 0
        contact = False
        try:
            with torch.no_grad():
                while not self.halt.is_set():
                    if self.activate.is_set() and not active:
                        self.plant.rotor_speed[:] = np.sqrt(
                            self.plant.profile.mass_kg
                            * self.plant.profile.gravity_mps2
                            / (4 * self.plant.profile.thrust_coefficient)
                        )
                        active = True
                    elapsed = self.flight_steps * self.plant.dt
                    running = active and not self.done.is_set()
                    s = self.plant.state
                    if running and self.flight_steps % 160 == 0:
                        state = self.root_state()
                        target = self.course.centers[self.course.index]
                        target_rotation = self.course.rotations[self.course.index]
                        transition_start = previous.copy()
                        passed = False
                        tilt = np.arccos(np.clip(self.plant.buffer[14], -1, 1))
                        if contact:
                            self.reason = "contact"
                        elif state[2] < 0.25:
                            self.reason = "floor"
                        elif tilt > np.deg2rad(75):
                            self.reason = "tilt"
                        elif elapsed >= self.duration:
                            self.reason = "time_out"
                        else:
                            passed = self.course.advance(previous, state[:3])
                            previous = state[:3].copy()
                            distance = float(
                                np.linalg.norm(
                                    state[:3] - self.course.centers[self.course.index]
                                )
                            )
                            if passed or distance < best_distance - 0.05:
                                stall = 0
                                best_distance = distance
                            else:
                                stall += 1
                            if self.course.complete:
                                self.reason = "complete"
                            elif distance > 40:
                                self.reason = "flyaway"
                            elif stall >= 250:
                                self.reason = "stalled"
                        observation_corners = self.course.corners(state[:3])
                        if self.control_count:
                            terms = race_reward(
                                transition_start,
                                state,
                                target,
                                target_rotation,
                                passed,
                                self.reason,
                                self.adapter.raw_action.numpy()[0],
                            )
                            self.reward_terms[self.reward_count] = [
                                terms[name] for name in TERM_NAMES
                            ]
                            self.rewards[self.reward_count] = sum(terms.values())
                            self.reward_count += 1
                        if self.reason:
                            self.terminal_state[:] = state
                            self.terminal_observation[:] = self.adapter.observe(
                                state, observation_corners, self.control_count
                            )[0].numpy()
                            self.done.set()
                            running = False
                        else:
                            inference_start = time.monotonic()
                            self.channels[:] = self.adapter.control(
                                state,
                                observation_corners,
                                self.control_count,
                            )
                            self.maximum_inference_s = max(
                                self.maximum_inference_s,
                                time.monotonic() - inference_start,
                            )
                            self.controls[self.control_count] = [
                                elapsed,
                                *self.adapter.observation[0].tolist(),
                                *self.adapter.raw_action[0].tolist(),
                                *self.channels,
                            ]
                            self.control_count += 1
                    if running and self.flight_steps % 16 == 0:
                        state = self.root_state()
                        # Observe the completed physics interval before recording
                        # the next interval's start, matching Isaac history indexing.
                        self.adapter.record(state)
                        self.samples[self.sample_count] = [
                            elapsed,
                            *state,
                            *self.plant.rotor_speed[0].tolist(),
                            *self.latest_command.tolist(),
                        ]
                        self.sample_count += 1
                        contact |= self.course.contact(
                            state[:3], s.rotation_world_body[0].numpy()
                        )
                    force = (
                        self.plant.specific_force_body[0].numpy()
                        if running and self.flight_steps
                        else s.rotation_world_body[0].numpy().T
                        @ np.array([0.0, 0.0, self.plant.profile.gravity_mps2])
                    )
                    packet = encode_fdm(
                        (count + 1) * self.plant.dt,
                        s.body_rate[0].numpy(),
                        force,
                        rotation_to_wxyz(s.rotation_world_body[0].numpy()),
                        s.velocity[0].numpy(),
                        s.position[0].numpy(),
                    )
                    pwm = link.exchange(packet)
                    self.latest_command = hardware_command(pwm)
                    if running:
                        command = self.latest_command
                        self.command_min = np.minimum(self.command_min, command)
                        self.command_max = np.maximum(self.command_max, command)
                        self.outside_static_fit += int(
                            ((command < 0.09555) | (command > 0.52876)).any()
                        )
                        self.plant.step(
                            speed(
                                command, np.array(self.voltage), self.coefficients
                            ).clip(HW.min_rotor_speed_rad_s, HW.max_rotor_speed_rad_s)[
                                None
                            ]
                        )
                        self.flight_steps += 1
                    count += 1
                    self.sim_time = count * self.plant.dt
                    self.halt.wait(self.plant.dt)
        except Exception as exc:  # noqa: BLE001 -- preserve actual worker failures
            self.error = repr(exc)
            self.done.set()
        finally:
            self.transport = {
                "slow_exchange_gaps": link.slow_gaps,
                "slow_roundtrips": link.slow_roundtrips,
                "packets": link.packets,
                "timeouts": link.timeouts,
                "maximum_output_age_s": link.maximum_age_s,
                "maximum_exchange_gap_s": link.maximum_exchange_gap_s,
                "maximum_roundtrip_s": link.maximum_roundtrip_s,
            }
            link.close()


def run(args: argparse.Namespace) -> dict:
    assert (
        1 <= args.duration <= 120 and 0 <= args.gate < 24 and 15 <= args.voltage <= 26
    )
    assert 0 <= args.height_offset <= 25
    os.environ["BF_SITL_PORT_OFFSET"] = str(args.port_offset)
    sys.path.insert(0, str(args.flightstack_sitl.resolve()))
    from bf_sitl import runtime
    from bf_sitl.fc import Msp
    from bf_sitl.validate import until

    assert runtime.listener() is None, "port is occupied"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rundir = output / "eeprom"
    rundir.mkdir()
    shutil.copy2(args.eeprom, rundir / "eeprom.bin")
    native = build_native(output / "native")
    torch.set_num_threads(1)
    flight = PolicyFlight(args, (runtime.STATE_PORT, 9005 + args.port_offset), native)
    inputs = {
        args.actor.resolve(),
        args.model.resolve(),
        args.eeprom.resolve(),
        (args.source / "obj/main/betaflight_SITL.elf").resolve(),
        Path(__file__).resolve(),
        native,
    }
    package = Path(__file__).resolve().parents[1]
    for category in ("interfaces", "randomization"):
        inputs.update((package / category).glob("*.py"))
    import cakeflight_numeric_sim

    inputs.update(Path(cakeflight_numeric_sim.__file__).parent.rglob("*.py"))
    inputs.update((package.parent / "hardware").rglob("*.py"))
    inputs.add(package.parent / "hardware/archer_b2.yaml")
    inputs.update((package.parent / "maps").glob("*.py"))
    inputs.add(package.parent / "hardware/dynamics/native_motor_plant.c")
    inputs.update(Path("hardware/dynamics").glob("physical*.py"))
    inputs.add(TRACK)
    inputs.add(package.parent / "train/rewards.py")
    inputs.add(package.parent / flight.course.contract["gate_usd_path"])
    inputs.update(
        p
        for p in Path("hardware/calibrations/aigp_drone691460").rglob("*")
        if p.is_file()
    )
    inputs.update(args.flightstack_sitl.rglob("*.py"))
    hashes = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(inputs)
    }
    (output / "inputs.json").write_text(json.dumps(hashes, indent=2) + "\n")
    environment = dict(
        os.environ,
        PYTHONPATH=str(args.flightstack_sitl.resolve()),
        BF_SITL_SRC=str(args.source.resolve()),
        BF_SITL_RUNDIR=str(rundir),
        SITL_LOCKSTEP="1",
        SITL_RATE_TELEMETRY="0",
    )
    rc = None
    failure = ""
    disarmed = False
    status = []
    startup = []
    started = time.monotonic()
    with (output / "firmware.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "bf_sitl", "run"],
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            assert runtime.wait_ready(timeout=10)
            with Msp(runtime.MSP) as msp:
                assert not msp.status()[0]
                gc.collect()
                flight.start()
                rc = RecordedRCStream(
                    runtime.TOOLS,
                    flight.channels,
                    args.duration + 120,
                    lambda: flight.sim_time,
                )
                last_startup_log = [0.0]

                def ready() -> bool:
                    assert not flight.error, flight.error
                    assert rc is not None and not rc.error, str(
                        rc.error if rc else "missing RC stream"
                    )
                    armed, blockers = msp.status()
                    if time.monotonic() - last_startup_log[0] > 2:
                        row = {
                            "sim_time_s": flight.sim_time,
                            "armed": armed,
                            "blockers": blockers,
                            "rc": msp.rc(),
                            "rc_frames": rc.sample_count,
                        }
                        startup.append(row)
                        print("PREFLIGHT " + json.dumps(row), flush=True)
                        last_startup_log[0] = time.monotonic()
                    return not blockers

                assert until(ready, 60, 0.1), msp.status()
                flight.channels[4] = 1800
                assert until(lambda: msp.status()[0], 5, 0.05)
                flight.channels[2] = flight.hover_rc
                hover_until = flight.sim_time + 0.5
                while flight.sim_time < hover_until:
                    assert not flight.error, flight.error
                    time.sleep(0.01)
                flight.activate.set()
                while not flight.done.wait(0.1):
                    armed, blockers = msp.status()
                    status.append([flight.sim_time, time.monotonic(), armed])
                    assert armed, (blockers, flight.reason)
                    assert not rc.error, rc.error
                    assert time.monotonic() - started < args.duration * 12 + 120, (
                        "excessive slowdown"
                    )
                assert not flight.error, flight.error
                assert msp.status()[0], "firmware disarmed before commanded disarm"
                flight.channels[2] = flight.channels[4] = 1000
                assert until(lambda: not msp.status()[0], 5, 0.05), "disarm failed"
                disarmed = True
        except Exception as exc:  # noqa: BLE001 -- retain failed experiment report
            failure = repr(exc)
        finally:
            if rc is not None:
                rc.stop()
            flight.halt.set()
            if flight.ident is not None:
                flight.join(2)
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    changed = [
        p
        for p, h in hashes.items()
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h
    ]
    report = {
        "track": str(TRACK),
        "required_targets": flight.course.required,
        "initial_course_index": flight.initial_course_index,
        "remaining_targets_at_start": flight.course.required
        - flight.initial_course_index,
        "full_start_completed": flight.course.complete and args.start == "handoff",
        "reward_count": flight.reward_count,
        "reward_contract": REWARD_CONTRACT,
        "reward_term_names": TERM_NAMES,
        "scope": "Actual exported actor -> integer MSP -> recorded-profile Betaflight -> measured native motor plant. Ideal estimator/calibrated projection; analytic collision termination, no impact solver or physical-transfer claim.",
        "runtime": {
            "numpy": np.__version__,
            "torch": torch.__version__,
            "numpy_madvise_hugepage": os.environ.get(
                "NUMPY_MADVISE_HUGEPAGE", "default"
            ),
            "recording_allocation": "private anonymous mmap with MADV_NOHUGEPAGE",
        },
        "failure": failure,
        "worker_errors": {
            "physics": flight.error,
            "rc": rc.error if rc else "not started",
        },
        "startup": startup,
        "transport_completed": not failure and disarmed and not changed,
        "policy_termination": flight.reason,
        "gates": flight.course.passed,
        "course_completed": flight.course.complete,
        "simulated_s": flight.flight_steps * flight.plant.dt,
        "wall_s": time.monotonic() - started,
        "seed": args.seed,
        "start": args.start,
        "gate": args.gate,
        "jitter": args.jitter,
        "height_offset_m": args.height_offset,
        "action_noise_std": args.action_noise_std,
        "response": args.response,
        "voltage": flight.voltage,
        "domain_randomization": args.domain_randomization,
        "gate_randomization": {
            "position_m": args.gate_position_m,
            "yaw_deg": args.gate_yaw_deg,
            "scale_fraction": args.course_scale_fraction,
        },
        "gate_centers": flight.course.centers.tolist(),
        "gate_yaws": flight.course.yaws.tolist(),
        "plant_profile": asdict(flight.plant.profile),
        "timing_role": args.timing_role,
        "timing_source": flight.adapter.timing_source,
        "initial_state": flight.initial_state.tolist(),
        "hover_rc": flight.hover_rc,
        "maximum_inference_s": flight.maximum_inference_s,
        "transport": flight.transport,
        "command_envelope": {
            "trained_min": 0.09555,
            "trained_max": 0.52876,
            "observed_min": flight.command_min.tolist()
            if flight.flight_steps
            else None,
            "observed_max": flight.command_max.tolist()
            if flight.flight_steps
            else None,
            "outside_fraction": flight.outside_static_fit / max(1, flight.flight_steps),
        },
        "changed_inputs": changed,
        "hashes": hashes,
    }
    np.savez_compressed(
        output / "trace.npz",
        state_samples=flight.samples[: flight.sample_count],
        rewards=flight.rewards[: flight.reward_count],
        reward_terms=flight.reward_terms[: flight.reward_count],
        terminal_observation=flight.terminal_observation,
        terminal_state=flight.terminal_state,
        policy_samples=flight.controls[: flight.control_count],
        status=np.asarray(status),
    )
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["actor", "model", "source", "eeprom", "flightstack-sitl", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--duration", type=float, default=90)
    parser.add_argument("--port-offset", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--start", choices=["handoff", "approach"], default="handoff")
    parser.add_argument("--gate", type=int, default=0)
    parser.add_argument("--jitter", action="store_true")
    parser.add_argument("--height-offset", type=float, default=0)
    parser.add_argument("--action-noise-std", nargs=4, type=float, default=[0.0] * 4)
    parser.add_argument(
        "--response", choices=["loaded_prior", "observed"], default="loaded_prior"
    )
    parser.add_argument(
        "--timing-role",
        choices=["clean", "train", "validation_stress", "reserved"],
        default="clean",
    )
    parser.add_argument("--voltage", type=float, default=22)
    parser.add_argument("--domain-randomization", action="store_true")
    parser.add_argument("--gate-position-m", type=float, default=0.0)
    parser.add_argument("--gate-yaw-deg", type=float, default=0.0)
    parser.add_argument("--course-scale-fraction", type=float, default=0.0)
    result = run(parser.parse_args())
    print(
        json.dumps({k: v for k, v in result.items() if k != "hashes"}, indent=2),
        flush=True,
    )
    raise SystemExit(0 if result["transport_completed"] else 1)
