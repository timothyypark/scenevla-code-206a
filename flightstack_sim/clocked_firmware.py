"""Drive a private Betaflight 4.4.3 process from the simulation clock."""

import os
import shutil
import socket
import struct
import subprocess
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
from bf_sitl import runtime
from bf_sitl.fc import Msp
from bf_sitl.sim import FDM, PACKET_INDEX_OF_SLOT
from sim.transport import IDLE

from flightstack_sim.numeric import NumericPlant

GYRO_HZ = 8000
ACK = struct.Struct("<d4f")


class ClockedFirmware:
    destination: tuple[str, int]

    def __init__(self, link: socket.socket, receiver: Msp, worker: ThreadPoolExecutor):
        self.link, self.receiver, self.worker = link, receiver, worker
        self.ticks = 0
        self.armed = False
        self.flags: list[str] = []
        self.motors = np.zeros(4)

    def control_cycle(
        self, plant: NumericPlant, frame: list[int], *, flying: bool
    ) -> None:
        """Send RC, service the FC scheduler for 20 sim ms, and consume each gyro ACK."""
        status_due = self.ticks % 800 == 0

        def command() -> None:
            self.receiver.set_rc(frame)
            if status_due:
                self.armed, self.flags = self.receiver.status()

        # MSP is serviced by the FC scheduler. Waiting for its reply before
        # sending sensor ticks would deadlock a paused firmware clock.
        receipt = self.worker.submit(command)
        gyro_ticks = round(plant.dt * GYRO_HZ)
        steps = round(0.02 / plant.dt)
        assert gyro_ticks * steps == 160 and np.isclose(gyro_ticks / GYRO_HZ, plant.dt)
        for _ in range(steps):
            state = plant.state()
            fields = (
                *(state.body_rates * [1, -1, -1]),
                *(-plant.specific_force),
                *state.orientation,
                *(state.velocity[[1, 0, 2]] * [1, 1, -1]),
                *(state.position[[1, 0, 2]] * [1, 1, -1]),
            )
            total = np.zeros(4)
            for _ in range(gyro_ticks):
                self.ticks += 1
                stamp = self.ticks / GYRO_HZ
                self.link.sendto(FDM.pack(stamp, *fields), self.destination)
                data, sender = self.link.recvfrom(1024)
                ack, *wire = ACK.unpack(data)
                assert sender[0] == "127.0.0.1" and ack == stamp, (
                    "Unmatched firmware tick"
                )
                total += wire
            self.motors = (total / gyro_ticks)[list(PACKET_INDEX_OF_SLOT)]
            if flying:
                plant.step(self.motors)
        receipt.result(timeout=1)

    @classmethod
    @contextmanager
    def open(
        cls, binary: Path, directory: Path, offset: int = 4600
    ) -> Generator["ClockedFirmware", None, None]:
        assert binary.is_file(), (
            "Build the clocked SITL with scripts/setup_vla_inference.sh"
        )
        assert 0 < offset <= 55000
        directory.mkdir()
        with ExitStack() as stack:
            link = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            link.bind(("127.0.0.1", 9005 + offset))
            link.settimeout(1.0)
            port = 5761 + offset
            assert not runtime.listener(port), "Private simulator port occupied"
            shutil.copyfile(runtime.packaged_eeprom(), directory / "eeprom.bin")
            log = stack.enter_context((directory / "firmware.log").open("w"))
            process = subprocess.Popen(
                [str(binary.resolve())],
                cwd=directory,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "SITL_LOCKSTEP": "1",
                    "BF_SITL_PORT_OFFSET": str(offset),
                },
            )

            def stop() -> None:
                process.terminate()
                try:
                    process.wait(2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

            stack.callback(stop)
            assert runtime.wait_ready(port=port, timeout=10) and process.poll() is None
            msp = stack.enter_context(Msp(f"127.0.0.1:{port}"))
            assert msp.identity()[:2] == ("BTFL", (4, 4, 3)) and not msp.status()[0]
            fc = cls(link, msp, stack.enter_context(ThreadPoolExecutor(max_workers=1)))
            fc.destination = ("127.0.0.1", 9003 + offset)
            yield fc

    def prepare(self, plant: NumericPlant) -> None:
        frame = IDLE.copy()
        for cycle in range(1000):
            self.control_cycle(plant, frame, flying=False)
            if cycle >= 100 and not self.flags:
                frame[4] = 1800
            if self.armed:
                return
        raise RuntimeError(f"Simulated firmware failed to arm: {self.flags}")

    def disarm(self, plant: NumericPlant) -> None:
        for _ in range(50):
            self.control_cycle(plant, IDLE, flying=False)
            if not self.armed:
                return
        raise RuntimeError("Simulated firmware did not acknowledge disarm")
