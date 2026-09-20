# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Real patched firmware: packet lockstep, RC-loss disarm, and physics watchdog."""

import gc
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/validation"))
from run_sitl_stability import MotorTransport, RecordedRCStream, encode_fdm

ROOT = Path(__file__).parents[1]
CAMPAIGN = ROOT / "logs/validation_20260920_090830"
SOURCE = Path(
    os.environ.get("AIGP_BF_SITL_SOURCE", "/tmp/aigp-betaflight-lockstep-patch-check")
)
DEPENDENCY = CAMPAIGN / "dependencies_recorded_02/sitl"
EEPROM = CAMPAIGN / "sitl_recorded_profile_validation_02/eeprom/eeprom.bin"


class Bench(threading.Thread):
    def __init__(self, ports: tuple[int, int]) -> None:
        super().__init__(daemon=True)
        self.ports = ports
        self.halt = threading.Event()
        self.pause = threading.Event()
        self.paused = threading.Event()
        self.sim_time = 0.0
        self.error = ""
        self.packets = 0
        self.maximum_roundtrip_s = 0.0

    def run(self) -> None:
        link = MotorTransport(0, self.ports, lockstep=True)
        try:
            while not self.halt.is_set():
                if self.pause.is_set():
                    self.paused.set()
                    while self.pause.is_set() and not self.halt.is_set():
                        self.halt.wait(0.001)
                packet = encode_fdm(
                    self.sim_time + 0.000125,
                    np.zeros(3),
                    np.array([0.0, 0.0, 9.80665]),
                    np.array([1.0, 0.0, 0.0, 0.0]),
                    np.zeros(3),
                    np.zeros(3),
                )
                link.exchange(packet)
                self.sim_time += 0.000125
                self.halt.wait(0.000125)
        except Exception as exc:  # noqa: BLE001 -- report worker failure to test
            self.error = repr(exc)
        finally:
            self.packets = link.packets
            self.maximum_roundtrip_s = link.maximum_roundtrip_s
            link.close()


@pytest.mark.skipif(
    not (SOURCE / "obj/main/betaflight_SITL.elf").exists() or not EEPROM.exists(),
    reason="requires pinned patched firmware and validated EEPROM",
)
def test_real_lockstep_rc_loss_and_paused_physics_watchdog(tmp_path: Path) -> None:
    offset = 1600
    os.environ["BF_SITL_PORT_OFFSET"] = str(offset)
    sys.path.insert(0, str(DEPENDENCY))
    from bf_sitl import runtime
    from bf_sitl.fc import Msp
    from bf_sitl.validate import RC_IDLE, until

    assert runtime.listener() is None
    shutil.copy2(EEPROM, tmp_path / "eeprom.bin")
    environment = dict(
        os.environ,
        PYTHONPATH=str(DEPENDENCY),
        BF_SITL_SRC=str(SOURCE),
        BF_SITL_RUNDIR=str(tmp_path),
        SITL_LOCKSTEP="1",
        SITL_RATE_TELEMETRY="0",
    )
    physics = Bench((runtime.STATE_PORT, 9005 + offset))
    channels = list(RC_IDLE)
    rc = None
    with (tmp_path / "firmware.log").open("w") as log:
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
                assert msp.identity() == ("BTFL", (4, 4, 3), (1, 45))
                assert not msp.status()[0]
                gc.collect()
                physics.start()
                rc = RecordedRCStream(
                    runtime.TOOLS, channels, 60, lambda: physics.sim_time
                )
                assert until(lambda: not msp.status()[1], 60, 0.1), msp.status()
                channels[4] = 1800
                assert until(lambda: msp.status()[0], 5, 0.05)
                channels[2] = 1300
                assert until(lambda: msp.rc()[3] == 1300, 5, 0.05), msp.rc()
                armed_until = physics.sim_time + 1
                while physics.sim_time < armed_until:
                    assert not physics.error, physics.error
                    assert msp.status()[0]
                    time.sleep(0.05)
                rc.stop()
                assert not rc.error, rc.error
                stopped = physics.sim_time
                samples = []
                deadline = time.monotonic() + 60
                while True:
                    armed, blockers = msp.status()
                    samples.append((physics.sim_time - stopped, armed, msp.rc()[3]))
                    if not armed:
                        break
                    assert not physics.error, physics.error
                    assert time.monotonic() < deadline, (
                        "RC-loss failsafe did not disarm"
                    )
                    time.sleep(0.05)
                elapsed = physics.sim_time - stopped
                assert 4.5 <= elapsed <= 6.5, (elapsed, blockers)
                assert all(m == 1000 for m in msp.motors()), msp.motors()
                np.savez_compressed(
                    tmp_path / "rc_loss_trace.npz", samples=np.array(samples)
                )
                (tmp_path / "rc_loss.txt").write_text(
                    f"disarmed_after_sim_s={elapsed}\nblockers={blockers}\n"
                )
                print(f"LOCKSTEP_RC_LOSS_DISARM_SIM_S={elapsed:.6f}", flush=True)
                physics.pause.set()
                assert physics.paused.wait(1)
                time.sleep(0.070)
                assert process.poll() is None
                physics.pause.clear()
                physics.join(2)
                assert not physics.is_alive()
                assert "physics exchange stalled" in physics.error, physics.error
                assert physics.maximum_roundtrip_s <= 0.050
                assert physics.packets > 10000
                print(
                    f"LOCKSTEP_PHYSICS_PAUSE={physics.error}; packets={physics.packets}; maximum_roundtrip_s={physics.maximum_roundtrip_s}",
                    flush=True,
                )
        finally:
            physics.halt.set()
            physics.pause.clear()
            if physics.ident is not None:
                physics.join(2)
            if rc is not None:
                rc.stop()
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
