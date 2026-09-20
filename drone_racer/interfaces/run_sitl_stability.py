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
import gc
import hashlib
import json
import math
import mmap
import os
import resource
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable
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

from hardware.archer_b2_profile import ARCHER_B2_HARDWARE as HW
from hardware.archer_b2_profile import BETAFLIGHT_TO_CANONICAL
from hardware.dynamics.fit_motor_response import speed
from hardware.dynamics.native_motor_plant import (
    NativeMotorQuadrotor,
    archer_motor_profile,
    build_native,
)


def recording_array(shape: tuple[int, ...]) -> np.ndarray:
    """Own a contiguous float64 trace buffer without transparent huge pages.

    NumPy's large malloc allocations can request huge pages. A measured three-
    value write across a2MiB boundary stalled for524ms. A private anonymous
    mapping lets only these buffers opt out, even if NumPy was already imported.
    ndarray.base retains the mapping for the complete lifetime of every view.
    """
    assert sys.platform == "linux"
    storage = mmap.mmap(-1, math.prod(shape) * 8, flags=mmap.MAP_PRIVATE)
    storage.madvise(mmap.MADV_NOHUGEPAGE)
    return np.ndarray(shape, dtype=np.float64, buffer=storage)


class MotorTransport:
    """Timestamp each received datagram; expire held outputs after a bounded age."""

    def __init__(
        self, wait_s: float, ports: tuple[int, int], lockstep: bool = False
    ) -> None:
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.bind(("127.0.0.1", ports[1]))
        # Linux x86_64 SO_TIMESTAMPNS_OLD, verified in asm-generic/socket.h.
        # Kernel receive time prevents an old queued datagram looking fresh.
        self.timestamp_option = getattr(socket, "SO_TIMESTAMPNS", 35)
        self.rx.setsockopt(socket.SOL_SOCKET, self.timestamp_option, 1)
        self.destination = ("127.0.0.1", ports[0])
        self.rx.setblocking(False)
        self.latest = np.zeros(4)
        self.received_at = 0.0
        self.packets = 0
        self.maximum_age_s = 0.0
        self.timeouts = 0
        self.wait_s = wait_s
        self.started = time.monotonic()
        self.last_exchange = self.started
        self.last_thread_cpu = time.thread_time()
        self.last_process_cpu = time.process_time()
        self.slow_gaps: list[dict[str, float]] = []
        self.slow_roundtrips: list[dict[str, float | None]] = []
        self.initial_usage = resource.getrusage(resource.RUSAGE_THREAD)
        self.lockstep = lockstep
        self.maximum_exchange_gap_s = 0.0
        self.maximum_roundtrip_s = 0.0

    def exchange(self, packet: bytes) -> np.ndarray:
        now = time.monotonic()
        thread_cpu, process_cpu = time.thread_time(), time.process_time()
        if now - self.last_exchange > 0.010 and len(self.slow_gaps) < 200:
            usage = resource.getrusage(resource.RUSAGE_THREAD)
            self.slow_gaps.append(
                {
                    "since_start_s": now - self.started,
                    "wall_gap_s": now - self.last_exchange,
                    "thread_cpu_s": thread_cpu - self.last_thread_cpu,
                    "process_cpu_s": process_cpu - self.last_process_cpu,
                    "thread_minor_faults": float(
                        usage.ru_minflt - self.initial_usage.ru_minflt
                    ),
                    "thread_major_faults": float(
                        usage.ru_majflt - self.initial_usage.ru_majflt
                    ),
                    "thread_voluntary_switches": float(
                        usage.ru_nvcsw - self.initial_usage.ru_nvcsw
                    ),
                    "thread_involuntary_switches": float(
                        usage.ru_nivcsw - self.initial_usage.ru_nivcsw
                    ),
                }
            )
        self.last_thread_cpu, self.last_process_cpu = thread_cpu, process_cpu
        self.maximum_exchange_gap_s = max(
            self.maximum_exchange_gap_s, now - self.last_exchange
        )
        assert now - self.last_exchange <= 0.050, (
            f"physics exchange stalled: {now - self.last_exchange:.3f} s"
        )
        self.last_exchange = now
        self.tx.sendto(packet, self.destination)
        sent = time.monotonic()
        readable, _, _ = select.select(
            [self.rx], [], [], 0.050 if self.lockstep else self.wait_s
        )
        awakened = time.monotonic()
        packet_age = None
        matched = not self.lockstep
        if not readable:
            self.timeouts += 1
        while True:
            try:
                data, ancillary, _, sender = self.rx.recvmsg(
                    65536, socket.CMSG_SPACE(16)
                )
            except BlockingIOError:
                break
            assert sender[0] == "127.0.0.1"
            if self.lockstep:
                assert len(data) == 24, "invalid lockstep acknowledgement"
                received_time = struct.unpack_from("=d", data)[0]
                requested_time = struct.unpack_from("=d", packet)[0]
                assert abs(received_time - requested_time) < 1e-9, (
                    "wrong lockstep sample"
                )
                data = data[8:]
                matched = True
            self.latest = decode_motors(data)
            timestamps = [
                value
                for level, kind, value in ancillary
                if level == socket.SOL_SOCKET and kind == self.timestamp_option
            ]
            assert len(timestamps) == 1, "missing kernel receive timestamp"
            seconds, nanoseconds = struct.unpack("@ll", timestamps[0])
            packet_age = (time.time_ns() - seconds * 10**9 - nanoseconds) / 1e9
            assert packet_age >= -0.001, "wall clock moved behind packet timestamp"
            self.received_at = time.monotonic() - max(0, packet_age)
            self.packets += 1
            if self.lockstep:
                break
        roundtrip = time.monotonic() - now
        self.maximum_roundtrip_s = max(self.maximum_roundtrip_s, roundtrip)
        if roundtrip > 0.010 and len(self.slow_roundtrips) < 200:
            usage = resource.getrusage(resource.RUSAGE_THREAD)
            self.slow_roundtrips.append(
                {
                    "since_start_s": now - self.started,
                    "requested_simulation_time_s": struct.unpack_from("=d", packet)[0]
                    if self.lockstep
                    else None,
                    "roundtrip_s": roundtrip,
                    "send_s": sent - now,
                    "select_wait_s": awakened - sent,
                    "receive_processing_s": now + roundtrip - awakened,
                    "packet_age_at_receive_s": packet_age,
                    "thread_cpu_s": time.thread_time() - thread_cpu,
                    "process_cpu_s": time.process_time() - process_cpu,
                    "thread_minor_faults": float(usage.ru_minflt),
                    "thread_major_faults": float(usage.ru_majflt),
                    "thread_voluntary_switches": float(usage.ru_nvcsw),
                    "thread_involuntary_switches": float(usage.ru_nivcsw),
                }
            )
        assert matched, "lockstep acknowledgement timed out"
        assert not self.lockstep or roundtrip <= 0.050, (
            "lockstep roundtrip exceeded 50 ms"
        )
        age = time.monotonic() - (self.received_at or self.started)
        self.maximum_age_s = max(self.maximum_age_s, age)
        assert age <= 0.050, f"motor output expired: {age:.3f} s"
        return self.latest.copy()

    def close(self) -> None:
        self.tx.close()
        self.rx.close()


class RecordedRCStream(threading.Thread):
    """The existing 50 Hz MSP stream, with send/ack timing retained for diagnosis."""

    def __init__(
        self,
        endpoint: str,
        channels: list[int],
        maximum_sim_s: float,
        simulation_time: Callable[[], float],
    ) -> None:
        super().__init__(daemon=True)
        self.endpoint, self.channels = endpoint, channels
        self.halt = threading.Event()
        self.error = ""
        self.samples = recording_array((round(maximum_sim_s * 60), 10))
        self.sample_count = 0
        self.simulation_time = simulation_time
        self.start()

    def run(self) -> None:
        from bf_sitl.fc import Msp

        try:
            with Msp(self.endpoint) as msp:
                while not self.halt.is_set():
                    started = time.monotonic()
                    channels = list(self.channels)
                    msp.set_rc(channels)
                    self.samples[self.sample_count] = [
                        started,
                        time.monotonic(),
                        *channels,
                    ]
                    self.sample_count += 1
                    next_frame = self.simulation_time() + 0.02
                    while (
                        not self.halt.is_set() and self.simulation_time() < next_frame
                    ):
                        self.halt.wait(0.001)
        except Exception as exc:  # noqa: BLE001 -- surface every worker failure
            self.error = repr(exc)

    def stop(self) -> None:
        self.halt.set()
        self.join(2)


class RateTelemetry:
    """Optional read-only firmware diagnostics, preallocated for fine-step runs."""

    def __init__(self, port: int, maximum_samples: int) -> None:
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        self.socket.bind(("127.0.0.1", port))
        self.socket.setblocking(False)
        self.samples = recording_array((maximum_samples, 14))
        self.count = 0

    def drain(self) -> None:
        while True:
            try:
                packet, sender = self.socket.recvfrom(1024)
            except BlockingIOError:
                return
            assert sender[0] == "127.0.0.1" and len(packet) == 112
            assert self.count < len(self.samples), (
                "firmware telemetry capacity exceeded"
            )
            self.samples[self.count] = np.frombuffer(packet, dtype="=f8")
            self.count += 1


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
        ports: tuple[int, int],
        rate_excitation: float,
        physics_dt: float,
        backend: str,
        native_library: Path,
        telemetry_port: int,
        lockstep: bool,
        prefault_recording: bool,
        yaw_drag_per_s: float,
        physics_cpu: int,
    ) -> None:
        super().__init__(daemon=True)
        self.halt = threading.Event()
        self.activate = threading.Event()
        self.error = ""
        self.channels = channels
        self.duration = duration
        self.voltage = voltage
        self.motor_wait_s = motor_wait_s
        self.ports = ports
        self.rate_excitation = rate_excitation
        self.lockstep = lockstep
        self.physics_cpu = physics_cpu
        self.physics_affinity: list[int] = []
        self.plant = (
            NativeMotorQuadrotor(profile, physics_dt, native_library, yaw_drag_per_s)
            if backend == "native"
            else BatchedMotorQuadrotor(profile, dt=physics_dt)
        )
        self.control_decimation = round(0.020 / physics_dt)
        self.sim_time = 0.0
        self.rates = rates_from_export(export)
        self.coefficients = np.asarray(model["coefficients_a_b"])[
            list(BETAFLIGHT_TO_CANONICAL)
        ]
        capacity = round(duration / self.plant.dt) + 2
        dimensions = {
            "t": (),
            "fdm_time_s": (),
            "wall_t": (),
            "position": (3,),
            "velocity": (3,),
            "rate": (3,),
            "requested_rate": (3,),
            "target": (3,),
            "tilt_rad": (),
            "pwm": (4,),
            "rc": (8,),
            "rotor_speed": (4,),
        }
        self.samples = {
            name: recording_array((capacity, *shape))
            for name, shape in dimensions.items()
        }
        self.sample_count = 0
        self.calibration: list[dict[str, Any]] = []
        self.latest_pwm = np.zeros(4)
        self.throttle_table = np.zeros((0, 2))
        self.transport_report: dict[str, Any] = {}
        self.step_wall = recording_array((round((duration + 90) / physics_dt) + 2,))
        self.step_count = 0
        self.gc_pauses = recording_array((100000, 3))
        self.gc_count = 0
        self.gc_started = 0.0
        self.done = threading.Event()
        self.stage_started = (0.0, 0.0)
        self.stage_maximum_s: dict[str, float] = {}
        self.slow_stages: list[dict[str, Any]] = []
        self.telemetry = (
            RateTelemetry(telemetry_port, round((duration + 90) / physics_dt) + 100)
            if telemetry_port
            else None
        )
        self.prefault_recording = prefault_recording
        self.prefault_wall_s = 0.0
        recording = [*self.samples.values(), self.step_wall, self.gc_pauses]
        if self.telemetry is not None:
            recording.append(self.telemetry.samples)
        self.recording_bytes = sum(v.nbytes for v in recording)
        if prefault_recording:
            started = time.monotonic()
            # Write each allocated page before starting the physics thread.
            # np.zeros alone may leave demand-zero pages untouched.
            for values in recording:
                values.fill(np.nan)
            self.prefault_wall_s = time.monotonic() - started

    def mark_stage(self, name: str) -> None:
        wall, cpu = time.monotonic(), time.thread_time()
        elapsed = wall - self.stage_started[0]
        self.stage_maximum_s[name] = max(self.stage_maximum_s.get(name, 0), elapsed)
        if elapsed > 0.010 and len(self.slow_stages) < 200:
            usage = resource.getrusage(resource.RUSAGE_THREAD)
            self.slow_stages.append(
                {
                    "stage": name,
                    "simulation_time_s": self.sim_time,
                    "wall_s": elapsed,
                    "thread_cpu_s": cpu - self.stage_started[1],
                    "minor_faults": usage.ru_minflt,
                    "major_faults": usage.ru_majflt,
                    "sample_count": self.sample_count,
                }
            )
        self.stage_started = (wall, cpu)

    def record_gc(self, phase: str, info: dict[str, int]) -> None:
        if phase == "start":
            self.gc_started = time.monotonic()
        elif self.gc_count < len(self.gc_pauses):
            self.gc_pauses[self.gc_count] = [
                self.gc_started,
                time.monotonic() - self.gc_started,
                info["generation"],
            ]
            self.gc_count += 1

    def motor_speed(self, pwm: np.ndarray) -> np.ndarray:
        return speed(
            hardware_command(pwm), np.array(self.voltage), self.coefficients
        ).clip(HW.min_rotor_speed_rad_s, HW.max_rotor_speed_rad_s)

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
        if self.rate_excitation:
            elapsed = float(s.time_s[0])
            segment = self.duration / 3
            axis = min(2, int(elapsed / segment))
            local_t = elapsed - axis * segment
            phase = (
                2 * np.pi * (0.5 * local_t + 0.5 * (8.0 - 0.5) / segment * local_t**2)
            )
            requested_rate[axis] += self.rate_excitation * np.sin(phase)
            requested_rate = np.clip(requested_rate, -2.0, 2.0)
        sticks = self.rates.stick_from_rate(requested_rate)
        sticks[2] *= -1  # BF yaw RC convention, source fc/rc.c
        collective = max(0.0, float(desired_acc @ rotation[:, 2]))
        throttle = round(
            float(
                np.interp(
                    collective, self.throttle_table[:, 1], self.throttle_table[:, 0]
                )
            )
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
        link = MotorTransport(self.motor_wait_s, self.ports, self.lockstep)
        gc.callbacks.append(self.record_gc)
        tick = time.monotonic()
        count, flight_steps = 0, 0
        active = False
        requested = np.zeros(3)
        try:
            if self.physics_cpu >= 0:
                os.sched_setaffinity(0, {self.physics_cpu})
            self.physics_affinity = sorted(os.sched_getaffinity(0))
            with torch.no_grad():
                while not self.halt.is_set():
                    started = time.monotonic()
                    self.stage_started = (started, time.thread_time())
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
                    if (
                        active
                        and not self.done.is_set()
                        and flight_steps % self.control_decimation == 0
                    ):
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
                    self.mark_stage("control_and_state")
                    packet = encode_fdm(
                        (count + 1) * self.plant.dt,
                        s.body_rate[0].numpy(),
                        force,
                        rotation_to_wxyz(s.rotation_world_body[0].numpy()),
                        s.velocity[0].numpy(),
                        s.position[0].numpy(),
                    )
                    self.mark_stage("fdm_encoding")
                    pwm = link.exchange(packet)
                    self.mark_stage("motor_exchange")
                    if self.telemetry is not None:
                        self.telemetry.drain()
                    self.mark_stage("telemetry_recording")
                    self.latest_pwm = pwm
                    if active and not self.done.is_set():
                        self.plant.step(self.motor_speed(pwm)[None])
                        self.mark_stage("plant_step")
                        flight_steps += 1
                        position, rate = s.position[0].numpy(), s.body_rate[0].numpy()
                        tilt = float(
                            np.arccos(
                                np.clip(float(s.rotation_world_body[0, 2, 2]), -1, 1)
                            )
                        )
                        sample = {
                            "t": elapsed,
                            "fdm_time_s": (count + 1) * self.plant.dt,
                            "wall_t": started,
                            "position": position,
                            "velocity": s.velocity[0].numpy(),
                            "rate": rate,
                            "requested_rate": requested,
                            "target": target,
                            "tilt_rad": tilt,
                            "pwm": pwm,
                            "rc": self.channels,
                            "rotor_speed": self.plant.rotor_speed[0].numpy(),
                        }
                        self.mark_stage("record_preparation")
                        for name, value in sample.items():
                            self.samples[name][self.sample_count] = value
                            self.mark_stage("record_" + name)
                        self.sample_count += 1
                        self.mark_stage("flight_recording")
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
                            # Keep FDM timestamps advancing until the owner
                            # confirms disarm. The packet-driven firmware clock
                            # intentionally pauses when FDM stops.
                    self.mark_stage("envelope_checks")
                    self.step_wall[self.step_count] = time.monotonic() - started
                    self.step_count += 1
                    count += 1
                    self.sim_time = count * self.plant.dt
                    # Slow simulation time when overloaded; never catch up with
                    # a burst that corrupts SITL's packet-derived clock rate.
                    tick = max(tick + self.plant.dt, time.monotonic())
                    self.halt.wait(max(0, tick - time.monotonic()))
        except Exception as exc:  # noqa: BLE001 -- worker failure is recorded and fails the run
            self.error = repr(exc)
        finally:
            gc.callbacks.remove(self.record_gc)
            if self.telemetry is not None:
                self.telemetry.drain()
                self.telemetry.socket.close()
            self.transport_report = {
                "slow_exchange_gaps": link.slow_gaps,
                "slow_roundtrips": link.slow_roundtrips,
                "physics_thread_affinity": self.physics_affinity,
                "stage_maximum_s": self.stage_maximum_s,
                "slow_stages": self.slow_stages,
                "recording_arrays": {
                    name: {
                        "address": values.ctypes.data,
                        "bytes": values.nbytes,
                        "row_bytes": values.strides[0],
                    }
                    for name, values in self.samples.items()
                },
                "prefault_recording": self.prefault_recording,
                "recording_allocation": "private anonymous mmap with MADV_NOHUGEPAGE",
                "prefault_wall_s": self.prefault_wall_s,
                "recording_bytes": self.recording_bytes,
                "numpy_madvise_hugepage": os.environ.get(
                    "NUMPY_MADVISE_HUGEPAGE", "default"
                ),
                "packets": link.packets,
                "timeouts": link.timeouts,
                "maximum_output_age_s": link.maximum_age_s,
                "maximum_exchange_gap_s": link.maximum_exchange_gap_s,
                "maximum_roundtrip_s": link.maximum_roundtrip_s,
                "lockstep": self.lockstep,
                "physics_dt_s": self.plant.dt,
                "firmware_clock": "fixed simulation increments",
                "receive_wait_s": self.motor_wait_s,
            }
            link.close()
            self.done.set()


def run(args: argparse.Namespace) -> None:
    assert args.duration >= 30 and 15 <= args.voltage <= 26
    assert 0 <= args.motor_wait_s <= 0.005
    assert 0 <= args.port_offset <= 55000
    assert 0 <= args.rate_excitation <= 1.0
    assert args.physics_dt in (0.000125, 0.00025, 0.0005, 0.001, 0.002)
    assert args.plant_backend == "native" or args.yaw_drag_per_s == 0
    assert args.physics_cpu >= -1 and args.firmware_cpu >= -1
    assert not args.lockstep or args.physics_dt <= 0.000125, (
        "lockstep must resolve the recorded 8 kHz gyro"
    )
    os.environ["BF_SITL_PORT_OFFSET"] = str(args.port_offset)
    sys.path.insert(0, str(args.flightstack_sitl.resolve()))
    from bf_sitl import runtime
    from bf_sitl.fc import Msp
    from bf_sitl.validate import RC_IDLE, until

    assert runtime.listener() is None, "SITL port belongs to another process"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    native_library = (
        build_native(output / "native")
        if args.plant_backend == "native"
        else output / "unused-native-library"
    )
    rundir = output / "eeprom"
    rundir.mkdir()
    shutil.copyfile(args.eeprom, rundir / "eeprom.bin")
    model = json.loads(args.model.read_text())
    profile = archer_motor_profile()
    if args.response == "observed":
        profile = replace(
            profile,
            motor_tau_up_s=model["tau_up_s"],
            motor_tau_down_s=model["tau_down_s"],
        )
    import cakeflight_numeric_sim

    dependency_roots = [
        args.flightstack_sitl.resolve(),
        Path(cakeflight_numeric_sim.__file__).resolve().parent,
    ]
    inputs = {
        args.model.resolve(),
        args.eeprom.resolve(),
        runtime.airframe_config().resolve(),
        runtime.sitl_overlay().resolve(),
        Path(__file__).resolve(),
        (
            Path(__file__).resolve().parents[2]
            / "hardware/dynamics/fit_motor_response.py"
        ).resolve(),
        (
            Path(__file__).resolve().parents[2]
            / "hardware/dynamics/native_motor_plant.py"
        ).resolve(),
        (
            Path(__file__).resolve().parents[2]
            / "hardware/dynamics/native_motor_plant.c"
        ).resolve(),
        (args.source / "obj/main/betaflight_SITL.elf").resolve(),
    }
    if args.plant_backend == "native":
        inputs.add(native_library)
    for root in dependency_roots:
        inputs.update(root.rglob("*.py"))
    hashes = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(inputs)
    }
    acceptance = {
        "requested_duration_s": args.duration,
        "maximum_position_error_m": 1.5,
        "maximum_tilt_deg": 30.0,
        "settled_position_rmse_m": 0.5,
        "settling_exclusion_s": 5.0,
        "maximum_motor_output_age_s": 0.050,
        "continuous_armed_status": True,
    }
    (output / "inputs.json").write_text(
        json.dumps({"hashes": hashes, "acceptance": acceptance}, indent=2) + "\n"
    )
    torch.set_num_threads(1)
    environment = dict(
        os.environ,
        PYTHONPATH=str(args.flightstack_sitl.resolve()),
        BF_SITL_SRC=str(args.source.resolve()),
        BF_SITL_RUNDIR=str(rundir),
        SITL_RATE_TELEMETRY="1" if args.rate_telemetry else "0",
        SITL_LOCKSTEP="1" if args.lockstep else "0",
    )
    physics = rc = None
    outcome = {"completed": False, "failure": ""}
    maximum_wall_s = args.duration * max(3, 0.006 / args.physics_dt) + 30
    status_samples = recording_array((round(maximum_wall_s * 11) + 100, 20))
    status_count = 0
    firmware_command = [sys.executable, "-m", "bf_sitl", "run"]
    if args.firmware_cpu >= 0:
        firmware_command = ["taskset", "-c", str(args.firmware_cpu), *firmware_command]
    firmware_affinities: dict[str, list[int]] = {}
    with (output / "firmware.log").open("w") as log:
        process = subprocess.Popen(
            firmware_command,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            assert runtime.wait_ready(timeout=10), "SITL failed to start"
            children = Path(f"/proc/{process.pid}/task/{process.pid}/children")
            firmware_pids = [process.pid, *map(int, children.read_text().split())]
            firmware_affinities = {
                task.name: sorted(os.sched_getaffinity(int(task.name)))
                for pid in firmware_pids
                for task in Path(f"/proc/{pid}/task").iterdir()
            }
            if args.firmware_cpu >= 0:
                assert all(
                    cpus == [args.firmware_cpu] for cpus in firmware_affinities.values()
                )
            channels = list(RC_IDLE)
            physics = FlightLoop(
                model,
                profile,
                runtime.airframe_config(),
                channels,
                args.duration,
                args.voltage,
                args.motor_wait_s,
                (
                    runtime.STATE_PORT,
                    9005 + args.port_offset if args.lockstep else runtime.MOTOR_PORT,
                ),
                args.rate_excitation,
                args.physics_dt,
                args.plant_backend,
                native_library,
                9004 + args.port_offset if args.rate_telemetry else 0,
                args.lockstep,
                args.prefault_recording,
                args.yaw_drag_per_s,
                args.physics_cpu,
            )
            with Msp(runtime.MSP) as msp:
                # A listening socket precedes application readiness. Do not
                # switch to packet time until the main loop can answer MSP.
                assert not msp.status()[0], "new SITL instance must be disarmed"
                gc.collect()  # collect startup/import cycles before timed I/O
                physics.start()
                rc = RecordedRCStream(
                    runtime.TOOLS,
                    channels,
                    args.duration * 3 + 60,
                    lambda: physics.sim_time,
                )
                clean_since = [0.0]

                def settled() -> bool:
                    blockers = msp.status()[1]
                    clean_since[0] = (
                        (clean_since[0] or time.monotonic()) if not blockers else 0.0
                    )
                    return clean_since[0] > 0 and time.monotonic() - clean_since[0] > 2

                assert until(settled, 60, 0.1), f"arming blocked: {msp.status()}"
                assert not physics.error, physics.error
                channels[4] = 1800
                assert until(lambda: msp.status()[0], 3), "SITL did not arm"
                for throttle in range(1100, 1701, 50):
                    channels[2] = throttle
                    calibration_until = physics.sim_time + 0.4
                    wall_deadline = time.monotonic() + 30
                    while physics.sim_time < calibration_until:
                        assert not physics.error, physics.error
                        assert time.monotonic() < wall_deadline, (
                            "calibration physics stopped"
                        )
                        time.sleep(0.01)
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
                channels[2] = round(
                    np.interp(
                        profile.gravity_mps2,
                        physics.throttle_table[:, 1],
                        physics.throttle_table[:, 0],
                    )
                )
                hover_until = physics.sim_time + 0.5
                while physics.sim_time < hover_until:
                    assert not physics.error, physics.error
                    time.sleep(0.01)
                physics.activate.set()
                started = last_report = time.monotonic()
                while not physics.done.wait(0.1):
                    assert not rc.error, str(rc.error)
                    armed, blockers = msp.status()
                    status_samples[status_count] = [time.monotonic(), armed, *msp.rc()]
                    status_count += 1
                    assert armed, f"firmware disarmed: {blockers}"
                    assert (
                        time.monotonic() - started
                        < args.duration * max(3, 0.006 / args.physics_dt) + 30
                    ), "excessive simulation slowdown"
                    if time.monotonic() - last_report >= 20:
                        print(
                            f"flight t={physics.samples['t'][physics.sample_count - 1]:.2f} position={physics.samples['position'][physics.sample_count - 1]}",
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
            if rc:
                rc.stop()
            if physics:
                physics.halt.set()
                if physics.ident is not None:
                    physics.join(2)
                if physics.error and not outcome["failure"]:
                    outcome["failure"] = physics.error
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    if physics is None:
        report = {**outcome, "qualified": False, "hashes": hashes, "stage": "startup"}
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        raise AssertionError(outcome["failure"])
    samples = {
        name: values[: physics.sample_count] for name, values in physics.samples.items()
    }
    metrics: dict[str, Any] = {}
    if physics.sample_count:
        error = samples["position"] - samples["target"]
        sample_time = samples["t"]
        settled_mask = np.ones(physics.sample_count, dtype=bool)
        for event_time in [
            0,
            args.duration / 3,
            args.duration / 2,
            2 * args.duration / 3,
        ]:
            settled_mask &= (sample_time < event_time) | (sample_time >= event_time + 5)
        metrics = {
            "position_rmse_m": np.sqrt(np.mean(error**2, axis=0)).tolist(),
            "max_position_error_m": float(np.max(np.linalg.norm(error, axis=1))),
            "max_tilt_deg": float(np.rad2deg(np.max(samples["tilt_rad"]))),
            "simulated_s": float(samples["t"][-1]),
            "samples": physics.sample_count,
            "wall_s": float(samples["wall_t"][-1] - samples["wall_t"][0]),
            "simulation_to_wall_ratio": float(
                (samples["t"][-1] - samples["t"][0])
                / (samples["wall_t"][-1] - samples["wall_t"][0])
            ),
            "flight_tick_gap_ms_p50_p99_max": (
                1000 * np.percentile(np.diff(samples["wall_t"]), [50, 99, 100])
            ).tolist(),
            "step_wall_ms_p50_p99_max": (
                1000
                * np.percentile(physics.step_wall[: physics.step_count], [50, 99, 100])
            ).tolist(),
            "settled_position_rmse_m": float(np.sqrt(np.mean(error[settled_mask] ** 2)))
            if settled_mask.any()
            else None,
        }
    changed_inputs = [
        path
        for path, digest in hashes.items()
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest
    ]
    qualified = bool(
        outcome["completed"]
        and not outcome["failure"]
        and not changed_inputs
        and metrics["simulated_s"] >= args.duration - 0.05
        and metrics["max_position_error_m"] <= acceptance["maximum_position_error_m"]
        and metrics["max_tilt_deg"] <= acceptance["maximum_tilt_deg"]
        and metrics["settled_position_rmse_m"] is not None
        and metrics["settled_position_rmse_m"] <= acceptance["settled_position_rmse_m"]
    )
    report = {
        **outcome,
        "qualified": qualified,
        "acceptance": acceptance,
        "changed_inputs": changed_inputs,
        "metrics": metrics,
        "transport": physics.transport_report,
        "worker_errors": {"physics": physics.error, "rc": rc.error if rc else ""},
        "gc_pauses_wall_t_duration_s_generation": physics.gc_pauses[
            : physics.gc_count
        ].tolist(),
        "plant_backend": args.plant_backend,
        "runtime": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "response": args.response,
        "yaw_drag_per_s": args.yaw_drag_per_s,
        "rate_excitation_rad_s": args.rate_excitation,
        "voltage": args.voltage,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "firmware_thread_affinities_at_startup": firmware_affinities,
        "port_offset": args.port_offset,
        "hashes": hashes,
        "scope": "ideal-state outer-loop diagnostic, measured static motor map, no perception or zero-shot transfer claim",
        "calibration": physics.calibration,
        "status_trace": "status_trace.npz",
        "status_samples": status_count,
    }
    np.savez_compressed(
        output / "status_trace.npz",
        wall_t=status_samples[:status_count, 0],
        armed=status_samples[:status_count, 1],
        rc=status_samples[:status_count, 2:],
    )
    if physics.telemetry is not None:
        telemetry = physics.telemetry.samples[: physics.telemetry.count]
        np.savez_compressed(
            output / "firmware_rate_trace.npz",
            simulation_time_s=telemetry[:, 0],
            internal_setpoint_deg_s=telemetry[:, 1:4],
            filtered_gyro_deg_s=telemetry[:, 4:7],
            pid_sum=telemetry[:, 7:10],
            motors_pwm_bf_order=telemetry[:, 10:14],
        )
        report["firmware_rate_telemetry_samples"] = len(telemetry)
    if rc and rc.sample_count > 1:
        rc_samples = rc.samples[: rc.sample_count]
        report["rc_timing"] = {
            "send_gap_ms_p50_p99_max": (
                1000 * np.percentile(np.diff(rc_samples[:, 0]), [50, 99, 100])
            ).tolist(),
            "ack_ms_p50_p99_max": (
                1000 * np.percentile(rc_samples[:, 1] - rc_samples[:, 0], [50, 99, 100])
            ).tolist(),
        }
        np.savez_compressed(
            output / "rc_trace.npz",
            sent_wall_t=rc_samples[:, 0],
            ack_wall_t=rc_samples[:, 1],
            channels=rc_samples[:, 2:],
        )
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(output / "trace.npz", allow_pickle=False, **samples)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in {"status_samples", "rc_samples", "hashes"}
            },
            indent=2,
        ),
        flush=True,
    )
    assert outcome["completed"] and not outcome["failure"], outcome["failure"]
    assert qualified, "qualification criteria failed; see report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flightstack-sitl", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--eeprom", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=120)
    parser.add_argument("--voltage", type=float, default=22)
    parser.add_argument("--yaw-drag-per-s", type=float, default=0)
    parser.add_argument("--physics-cpu", type=int, default=-1)
    parser.add_argument("--firmware-cpu", type=int, default=-1)
    parser.add_argument("--motor-wait-s", type=float, default=0.0)
    parser.add_argument("--port-offset", type=int, default=400)
    parser.add_argument("--rate-excitation", type=float, default=0.0)
    parser.add_argument("--rate-telemetry", action="store_true")
    parser.add_argument("--lockstep", action="store_true")
    parser.add_argument("--prefault-recording", action="store_true")
    parser.add_argument("--physics-dt", type=float, default=0.002)
    parser.add_argument(
        "--plant-backend", choices=["native", "torch"], default="native"
    )
    parser.add_argument(
        "--response", choices=["loaded_prior", "observed"], default="loaded_prior"
    )
    run(parser.parse_args())
