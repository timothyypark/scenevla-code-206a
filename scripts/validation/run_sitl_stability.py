# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Sustained local Betaflight flight tests using the external measured motor plant.

The outer position controller reads ideal simulator state to isolate firmware,
plant and transport stability. This is not a deployed perception-policy test.
No serial devices or aircraft interfaces are opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from cakeflight_numeric_sim.betaflight import (
    decode_motors,
    encode_fdm,
    rates_from_export,
)
from cakeflight_numeric_sim.conventions import rotation_to_wxyz
from cakeflight_numeric_sim.motor_dynamics import (
    BatchedMotorQuadrotor,
    MotorPlantProfile,
)
from fit_motor_response import speed


class MotorTransport:
    """Timestamp each received datagram; expire held outputs after a bounded age."""

    def __init__(self, wait_s: float) -> None:
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.bind(("127.0.0.1", 9002))
        self.rx.setblocking(False)
        self.latest = np.zeros(4)
        self.received_at = 0.0
        self.packets = 0
        self.maximum_age_s = 0.0
        self.timeouts = 0
        self.wait_s = wait_s
        self.started = time.monotonic()

    def exchange(self, packet: bytes) -> np.ndarray:
        self.tx.sendto(packet, ("127.0.0.1", 9003))
        readable, _, _ = select.select([self.rx], [], [], self.wait_s)
        if not readable:
            self.timeouts += 1
        while True:
            try:
                data, sender = self.rx.recvfrom(65536)
            except BlockingIOError:
                break
            assert sender[0] == "127.0.0.1"
            self.latest = decode_motors(data)
            self.received_at = time.monotonic()
            self.packets += 1
        age = time.monotonic() - (self.received_at or self.started)
        self.maximum_age_s = max(self.maximum_age_s, age)
        assert age <= 0.050, f"motor output expired: {age:.3f} s"
        return self.latest.copy()

    def close(self) -> None:
        self.tx.close()
        self.rx.close()


def hardware_command(pwm: np.ndarray) -> np.ndarray:
    """Match BF 4.4.3 analog and DShot mixer endpoints from the airframe export.

    SITL: PWM 1070..2000. Hardware: normalized DShot 0.055..1.0.
    Applies only while armed; zero PWM is a stopped motor, not idle.
    """
    return np.where(pwm > 0, 0.055 + np.clip((pwm - 0.070) / 0.930, 0, 1) * 0.945, 0)


class FlightLoop(threading.Thread):
    def __init__(
        self,
        model: dict[str, Any],
        profile: MotorPlantProfile,
        export: Path,
        channels: list[int],
        duration: float,
        voltage: float,
        motor_wait_s: float,
    ) -> None:
        super().__init__(daemon=True)
        self.halt = threading.Event()
        self.activate = threading.Event()
        self.error = ""
        self.channels = channels
        self.duration = duration
        self.voltage = voltage
        self.motor_wait_s = motor_wait_s
        self.plant = BatchedMotorQuadrotor(profile, dt=0.002)
        self.rates = rates_from_export(export)
        self.coefficients = np.asarray(model["coefficients_a_b"])[[3, 1, 0, 2]]
        self.samples: list[dict[str, Any]] = []
        self.calibration: list[dict[str, Any]] = []
        self.latest_pwm = np.zeros(4)
        self.throttle_table = np.zeros((0, 2))
        self.transport_report: dict[str, Any] = {}
        self.step_wall: list[float] = []
        self.done = threading.Event()

    def motor_speed(self, pwm: np.ndarray) -> np.ndarray:
        return speed(hardware_command(pwm), np.array(self.voltage), self.coefficients)

    def controls(self, target: np.ndarray) -> tuple[list[int], np.ndarray]:
        s, p = self.plant.state, self.plant.profile
        pos, vel, rotation = (
            s.position[0].numpy(),
            s.velocity[0].numpy(),
            s.rotation_world_body[0].numpy(),
        )
        desired_acc = np.clip(2.0 * (target - pos) - 2.2 * vel, -4.0, 4.0)
        desired_acc[2] += p.gravity_mps2
        z = desired_acc / np.linalg.norm(desired_acc)
        y = np.cross(z, [1.0, 0.0, 0.0])
        y /= np.linalg.norm(y)
        desired_rotation = np.stack([np.cross(y, z), y, z], axis=1)
        skew = 0.5 * (rotation.T @ desired_rotation - desired_rotation.T @ rotation)
        requested_rate = np.clip(
            4.0 * np.array([skew[2, 1], skew[0, 2], skew[1, 0]]), -2.0, 2.0
        )
        sticks = self.rates.stick_from_rate(requested_rate)
        sticks[2] *= -1  # BF yaw RC convention, source fc/rc.c
        collective = max(0.0, float(desired_acc @ rotation[:, 2]))
        throttle = round(
            np.interp(collective, self.throttle_table[:, 1], self.throttle_table[:, 0])
        )
        values = [
            round(1500 + 500 * sticks[0]),
            round(1500 + 500 * sticks[1]),
            throttle,
            round(1500 + 500 * sticks[2]),
            1800,
            1000,
            1000,
            1000,
        ]
        return values, requested_rate

    def run(self) -> None:
        link = MotorTransport(self.motor_wait_s)
        tick = time.monotonic()
        count, flight_steps = 0, 0
        active = False
        requested = np.zeros(3)
        try:
            with torch.no_grad():
                while not self.halt.is_set():
                    started = time.monotonic()
                    s, p = self.plant.state, self.plant.profile
                    if self.activate.is_set() and not active:
                        assert len(self.throttle_table) >= 4
                        s.position[0, 2] = 2.0
                        self.plant.rotor_speed[:] = np.sqrt(
                            p.mass_kg * p.gravity_mps2 / (4 * p.thrust_coefficient)
                        )
                        active = True
                    elapsed = flight_steps * self.plant.dt
                    target = np.array([0.0, 0.0, 2.0])
                    if elapsed >= self.duration / 3:
                        target[0] = 1.0
                    if elapsed >= 2 * self.duration / 3:
                        target[1] = 1.0
                    if active and flight_steps % 10 == 0:
                        self.channels[:], requested = self.controls(target)
                    if active and flight_steps == round(
                        self.duration / (2 * self.plant.dt)
                    ):
                        s.velocity[0, 1] += 1.0  # declared impulse disturbance
                    self.plant.wind_world[0, 0] = (
                        2.0
                        if self.duration / 2 < elapsed < 2 * self.duration / 3
                        else 0.0
                    )
                    force = (
                        self.plant.specific_force_body[0].numpy()
                        if active and flight_steps
                        else np.array([0.0, 0.0, p.gravity_mps2])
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
                    self.latest_pwm = pwm
                    if active:
                        self.plant.step(self.motor_speed(pwm)[None])
                        flight_steps += 1
                        position, rate = s.position[0].numpy(), s.body_rate[0].numpy()
                        tilt = float(
                            np.arccos(
                                np.clip(float(s.rotation_world_body[0, 2, 2]), -1, 1)
                            )
                        )
                        self.samples.append(
                            {
                                "t": elapsed,
                                "wall_t": started,
                                "position": position.tolist(),
                                "velocity": s.velocity[0].tolist(),
                                "rate": rate.tolist(),
                                "requested_rate": requested.tolist(),
                                "target": target.tolist(),
                                "tilt_rad": tilt,
                                "pwm": pwm.tolist(),
                                "rc": list(self.channels),
                                "rotor_speed": self.plant.rotor_speed[0].tolist(),
                            }
                        )
                        assert (
                            np.isfinite(position).all() and np.isfinite(rate).all()
                        ), "nonfinite plant"
                        assert (
                            position[2] > 0.1 and np.linalg.norm(position - target) < 10
                        ), "position escaped test envelope"
                        assert tilt < np.deg2rad(60) and np.max(np.abs(rate)) < 20, (
                            "attitude escaped test envelope"
                        )
                        if elapsed >= self.duration:
                            self.done.set()
                            break
                    self.step_wall.append(time.monotonic() - started)
                    count += 1
                    # Slow simulation time when overloaded; never catch up with
                    # a burst that corrupts SITL's packet-derived clock rate.
                    tick = max(tick + self.plant.dt, time.monotonic())
                    self.halt.wait(max(0, tick - time.monotonic()))
        except Exception as exc:  # noqa: BLE001 -- worker failure is recorded and fails the run
            self.error = repr(exc)
        finally:
            self.transport_report = {
                "packets": link.packets,
                "timeouts": link.timeouts,
                "maximum_output_age_s": link.maximum_age_s,
                "physics_dt_s": self.plant.dt,
                "firmware_clock": "fixed simulation increments",
                "receive_wait_s": self.motor_wait_s,
            }
            link.close()
            self.done.set()


def run(args: argparse.Namespace) -> None:
    assert args.duration >= 30 and 15 <= args.voltage <= 26
    assert 0 <= args.motor_wait_s <= 0.005
    sys.path.insert(0, str(args.flightstack_sitl.resolve()))
    from bf_sitl import runtime
    from bf_sitl.fc import Msp
    from bf_sitl.validate import RC_IDLE, rc_stream, until

    assert runtime.listener() is None, "SITL port belongs to another process"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rundir = output / "eeprom"
    rundir.mkdir()
    shutil.copyfile(args.eeprom, rundir / "eeprom.bin")
    model = json.loads(args.model.read_text())
    profile = MotorPlantProfile()
    if args.response == "observed":
        profile = replace(
            profile,
            motor_tau_up_s=model["tau_up_s"],
            motor_tau_down_s=model["tau_down_s"],
        )
    torch.set_num_threads(1)
    environment = dict(
        os.environ,
        PYTHONPATH=str(args.flightstack_sitl.resolve()),
        BF_SITL_SRC=str(args.source.resolve()),
        BF_SITL_RUNDIR=str(rundir),
    )
    physics = rc = None
    outcome = {"completed": False, "failure": ""}
    status_samples: list[dict[str, Any]] = []
    with (output / "firmware.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "bf_sitl", "run"],
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            assert runtime.wait_ready(timeout=10), "SITL failed to start"
            channels = list(RC_IDLE)
            physics = FlightLoop(
                model,
                profile,
                runtime.airframe_config(),
                channels,
                args.duration,
                args.voltage,
                args.motor_wait_s,
            )
            physics.start()
            rc = rc_stream(channels)
            with Msp(runtime.MSP) as msp:
                clean_since = [0.0]

                def settled() -> bool:
                    blockers = msp.status()[1]
                    clean_since[0] = (
                        (clean_since[0] or time.monotonic()) if not blockers else 0.0
                    )
                    return clean_since[0] > 0 and time.monotonic() - clean_since[0] > 2

                assert until(settled, 15, 0.1), f"arming blocked: {msp.status()}"
                assert not physics.error, physics.error
                channels[4] = 1800
                assert until(lambda: msp.status()[0], 3), "SITL did not arm"
                for throttle in range(1100, 1701, 50):
                    channels[2] = throttle
                    time.sleep(0.4)
                    pwm = physics.latest_pwm.copy()
                    acceleration = float(
                        np.sum(physics.motor_speed(pwm) ** 2)
                        * profile.thrust_coefficient
                        / profile.mass_kg
                    )
                    physics.calibration.append(
                        {
                            "rc_throttle": throttle,
                            "pwm": pwm.tolist(),
                            "collective_mps2": acceleration,
                        }
                    )
                physics.throttle_table = np.array(
                    [
                        [r["rc_throttle"], r["collective_mps2"]]
                        for r in physics.calibration
                    ]
                )
                assert (np.diff(physics.throttle_table[:, 1]) > 0).all(), (
                    "nonmonotonic mixer calibration"
                )
                assert (
                    physics.throttle_table[0, 1]
                    < profile.gravity_mps2
                    < physics.throttle_table[-1, 1]
                ), "hover outside calibrated collective range"
                physics.activate.set()
                started = last_report = time.monotonic()
                while not physics.done.wait(0.1):
                    assert not rc.error, str(rc.error)
                    armed, blockers = msp.status()
                    status_samples.append(
                        {
                            "wall_t": time.monotonic(),
                            "armed": armed,
                            "blockers": blockers,
                            "rc": msp.rc(),
                        }
                    )
                    assert armed, f"firmware disarmed: {blockers}"
                    assert time.monotonic() - started < args.duration * 3 + 30, (
                        "excessive simulation slowdown"
                    )
                    if time.monotonic() - last_report >= 20:
                        print(
                            f"flight t={physics.samples[-1]['t']:.2f} position={physics.samples[-1]['position']}",
                            flush=True,
                        )
                        last_report = time.monotonic()
                assert not physics.error, physics.error
                outcome["completed"] = bool(msp.status()[0])
                assert outcome["completed"], "firmware disarmed during flight test"
                channels[2], channels[4] = 1000, 1000
                assert until(lambda: not msp.status()[0], 3), "disarm failed"
        except Exception as exc:  # noqa: BLE001 -- preserve failed experiment artifacts
            outcome["failure"] = repr(exc)
        finally:
            if physics:
                physics.channels[2], physics.channels[4] = 1000, 1000
                physics.halt.set()
                physics.join(2)
            if rc:
                rc.stop()
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    assert physics is not None
    samples = physics.samples
    metrics: dict[str, Any] = {}
    if samples:
        error = np.array([np.array(s["position"]) - s["target"] for s in samples])
        metrics = {
            "position_rmse_m": np.sqrt(np.mean(error**2, axis=0)).tolist(),
            "max_position_error_m": float(np.linalg.norm(error, axis=1).max()),
            "max_tilt_deg": float(np.rad2deg(max(s["tilt_rad"] for s in samples))),
            "simulated_s": samples[-1]["t"],
            "samples": len(samples),
            "wall_s": samples[-1]["wall_t"] - samples[0]["wall_t"],
            "step_wall_ms_p50_p99_max": (
                1000 * np.percentile(physics.step_wall, [50, 99, 100])
            ).tolist(),
        }
    hashes = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            args.model,
            args.eeprom,
            runtime.airframe_config(),
            runtime.sitl_overlay(),
            Path(__file__),
        ]
    }
    dependencies: set[str] = set()
    for name, module in sys.modules.items():
        filename = getattr(module, "__file__", None)
        if filename and name.startswith(("bf_sitl", "cakeflight_numeric_sim")):
            dependencies.add(str(Path(filename).resolve()))
    hashes.update(
        {
            path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in sorted(dependencies)
        }
    )
    hashes[str(args.source / "obj/main/betaflight_SITL.elf")] = hashlib.sha256(
        (args.source / "obj/main/betaflight_SITL.elf").read_bytes()
    ).hexdigest()
    report = {
        **outcome,
        "metrics": metrics,
        "transport": physics.transport_report,
        "response": args.response,
        "voltage": args.voltage,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "hashes": hashes,
        "scope": "ideal-state outer-loop diagnostic, measured static motor map, no perception or zero-shot transfer claim",
        "calibration": physics.calibration,
        "status_samples": status_samples,
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (output / "trace.json").write_text(json.dumps(samples, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    assert outcome["completed"] and not outcome["failure"], outcome["failure"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flightstack-sitl", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--eeprom", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=120)
    parser.add_argument("--voltage", type=float, default=22)
    parser.add_argument("--motor-wait-s", type=float, default=0.0)
    parser.add_argument(
        "--response", choices=["loaded_prior", "observed"], default="loaded_prior"
    )
    run(parser.parse_args())
