"""Own the local Betaflight process, sensor link and watchdog-protected RC writer."""

import os
import shutil
import subprocess
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from bf_sitl import runtime
from bf_sitl.fc import Msp
from bf_sitl.sim import SimLink
from control.state import StateVector
from sim.transport import IDLE, Commands

from flightstack_sim.scoring import Array


class Firmware:
    def __init__(self, binary: Path, directory: Path, attach: bool, warning_only: bool = False) -> None:
        self.binary, self.directory, self.attach = binary, directory, attach
        self.resources = ExitStack()
        self.commands = Commands()
        self.warning_only = warning_only
        self.last_warning_at = float("-inf")
        self.halt = threading.Event()
        self.sensor_halt = threading.Event()
        self.error = ""
        self.armed = False
        self.flags: list[str] = []
        self.altitude_m: float | None = None
        self.altitude_sequence = 0
        self.received = 0
        self.motors = np.zeros(4)
        self.disarmed_at_exit = False
        self.rc_packets, self.rc_max_gap = 0, 0.0
        self.sensor = (
            StateVector(np.zeros(3), np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), 0.0),
            np.array([0.0, 0.0, 9.81]),
        )
        self.last_motor_at = time.monotonic()

    def __enter__(self) -> "Firmware":
        try:
            if not self.attach:
                assert self.binary.is_file(), f"Build SITL first (make sitl-build): {self.binary}"
                assert not runtime.listener() and not runtime.listener(runtime.TOOLS_PORT), "SITL ports already in use"
                self.directory.mkdir(parents=True, exist_ok=True)
                shutil.copy2(runtime.packaged_eeprom(), self.directory / "eeprom.bin")
                log = self.resources.enter_context((self.directory / "firmware.log").open("w"))
                self.process = subprocess.Popen(
                    [str(self.binary.resolve())],
                    cwd=self.directory,
                    stdout=log,
                    stderr=log,
                    env={**os.environ, "SITL_WALL_CLOCK": "1"},
                )
                self.resources.callback(self.stop_process)
            assert runtime.wait_ready(timeout=15), "Local Betaflight SITL did not start"
            self.monitor = self.resources.enter_context(Msp(runtime.MSP))
            assert self.monitor.identity()[:2] == ("BTFL", (4, 4, 3)), "Expected Betaflight 4.4.3 SITL"
            assert not self.monitor.status()[0], "SITL must be disarmed before attaching"
            self.link = self.resources.enter_context(SimLink())
            self.sensor_thread = threading.Thread(target=self.stream_sensors, daemon=True)
            self.sensor_thread.start()
            self.resources.callback(self.stop_sensors)
            self.thread = threading.Thread(target=self.stream_rc, daemon=True)
            self.thread.start()
            self.resources.callback(self.stop_stream)
            return self
        except BaseException:
            self.resources.close()
            raise

    def stream_rc(self) -> None:
        try:
            with Msp(runtime.TOOLS) as port:
                previous = time.monotonic()
                while not self.halt.is_set():
                    now = time.monotonic()
                    self.rc_max_gap = max(self.rc_max_gap, now - previous)
                    previous = now
                    # In the requested simulation mode, a renderer pause is a
                    # warning, not a synthetic AUX-low command. Stock BF still
                    # owns its RX/failsafe behavior if this actual stream stops.
                    port.set_rc(self.commands.frame.copy() if self.warning_only else self.commands.current(now))
                    self.rc_packets += 1
                    self.halt.wait(0.01)
                port.set_rc(IDLE)
        except Exception as exc:
            self.error = repr(exc)

    def exchange(self, state: StateVector, specific_force: Array) -> Array:
        assert not self.error, self.error
        self.sensor = (state, specific_force.copy())
        now = time.monotonic()
        if now - self.last_motor_at >= 0.5:
            if not self.warning_only:
                raise AssertionError("Stale Betaflight motor feedback")
            if now - self.last_warning_at >= 1.0:
                print("[sim] WARNING: stale Betaflight motor feedback; retaining last finite motors", flush=True)
                self.last_warning_at = now
        return self.motors.copy()

    def stream_sensors(self) -> None:
        """Keep stock SITL's wall clock and MSP alive across rendering/polling.

        The latest physics sample is held between plant steps. This is an
        asynchronous HIL-style exchange, not Cakeflight's FDM-clock lockstep.
        """
        try:
            origin = time.monotonic()
            self.last_motor_at = origin
            while not self.sensor_halt.is_set():
                state, force = self.sensor
                previous = self.link.last_motor_monotonic
                motors = self.link.step(
                    time.monotonic() - origin,
                    gyro=state.body_rates * [1, -1, -1],
                    accel=-force,
                    quat=state.orientation,
                    velocity=state.velocity[[1, 0, 2]] * [1, 1, -1],
                    position=state.position[[1, 0, 2]] * [1, 1, -1],
                )
                if self.link.last_motor_monotonic != previous:
                    assert motors is not None and self.link.last_motor_monotonic is not None
                    values = np.asarray(motors, dtype=float)
                    assert np.isfinite(values).all(), "Nonfinite Betaflight motor packet"
                    self.motors, self.last_motor_at = values, self.link.last_motor_monotonic
                    self.received += 1
                self.sensor_halt.wait(0.001)
        except Exception as exc:
            self.error = repr(exc)

    def stop_sensors(self) -> None:
        self.sensor_halt.set()
        self.sensor_thread.join(timeout=2)

    def status(self) -> tuple[bool, list[str]]:
        self.armed, self.flags = self.monitor.status()[:2]
        self.altitude_m, _ = self.monitor.altitude()
        self.altitude_sequence += 1
        return self.armed, self.flags

    def stop_stream(self) -> None:
        self.commands.touch(IDLE)
        time.sleep(0.15)
        self.halt.set()
        self.thread.join(timeout=2)
        try:
            self.disarmed_at_exit = not self.monitor.status()[0]
        except OSError:
            self.disarmed_at_exit = False

    def stop_process(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def __exit__(self, *exc: object) -> None:
        self.resources.close()
