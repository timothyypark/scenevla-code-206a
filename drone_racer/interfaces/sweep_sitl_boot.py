# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Repeated cold boots of real lockstep firmware with a held upright sensor state."""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from drone_racer.interfaces.run_sitl_stability import (
    MotorTransport,
    RecordedRCStream,
    encode_fdm,
)


class HeldSensors(threading.Thread):
    def __init__(self, ports: tuple[int, int]) -> None:
        super().__init__(daemon=True)
        self.ports = ports
        self.halt = threading.Event()
        self.sim_time = 0.0
        self.error = ""
        self.packets = 0
        self.maximum_roundtrip_s = 0.0

    def run(self) -> None:
        link = MotorTransport(0, self.ports, lockstep=True)
        try:
            count = 0
            while not self.halt.is_set():
                stamp = (count + 1) * 0.000125
                packet = encode_fdm(
                    stamp,
                    np.zeros(3),
                    np.array([0.0, 0.0, 9.80665]),
                    np.array([2**-0.5, 0.0, 0.0, 2**-0.5]),
                    np.zeros(3),
                    np.zeros(3),
                )
                link.exchange(packet)
                count += 1
                self.sim_time = stamp
                self.halt.wait(0.000125)
        except Exception as exc:  # noqa: BLE001 -- preserve experimental failure
            self.error = repr(exc)
        finally:
            self.packets = link.packets
            self.maximum_roundtrip_s = link.maximum_roundtrip_s
            link.close()


def run(args: argparse.Namespace) -> dict:
    assert 1 <= args.trials <= 100 and 8 <= args.maximum_sim_s <= 15
    os.environ["BF_SITL_PORT_OFFSET"] = str(args.port_offset)
    sys.path.insert(0, str(args.flightstack_sitl.resolve()))
    from bf_sitl import runtime
    from bf_sitl.fc import Msp
    from bf_sitl.validate import RC_IDLE, until

    assert runtime.listener() is None, "another process owns the port"
    args.output.mkdir(parents=True, exist_ok=False)
    paths = [
        Path(__file__),
        Path(__file__).resolve().parents[2]
        / "drone_racer/interfaces/run_sitl_stability.py",
        Path(__file__).resolve().parents[2]
        / "drone_racer/dynamics/native_motor_plant.py",
        Path(__file__).resolve().parents[2]
        / "drone_racer/dynamics/fit_motor_response.py",
        args.source / "obj/main/betaflight_SITL.elf",
        args.eeprom,
        *args.flightstack_sitl.rglob("*.py"),
    ]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (args.output / "inputs.json").write_text(json.dumps(hashes, indent=2) + "\n")
    trials = []
    for trial in range(args.trials):
        directory = args.output / f"trial_{trial:02d}"
        directory.mkdir()
        shutil.copy2(args.eeprom, directory / "eeprom.bin")
        environment = dict(
            os.environ,
            PYTHONPATH=str(args.flightstack_sitl.resolve()),
            BF_SITL_SRC=str(args.source.resolve()),
            BF_SITL_RUNDIR=str(directory.resolve()),
            SITL_LOCKSTEP="1",
            SITL_RATE_TELEMETRY="0",
        )
        physics = HeldSensors((runtime.STATE_PORT, 9005 + args.port_offset))
        channels = list(RC_IDLE)
        rc = None
        failure = ""
        ready = False
        disarmed = False
        samples = []
        started = time.monotonic()
        with (directory / "firmware.log").open("w") as log:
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
                    physics.start()
                    rc = RecordedRCStream(
                        runtime.TOOLS,
                        channels,
                        60,
                        lambda current=physics: current.sim_time,
                    )
                    while physics.sim_time < args.maximum_sim_s:
                        armed, blockers = msp.status()
                        samples.append([physics.sim_time, armed, blockers])
                        assert not physics.error, physics.error
                        assert not rc.error, rc.error
                        assert time.monotonic() - started < 75, "wall timeout"
                        if not blockers:
                            ready = True
                            channels[4] = 1800
                            assert until(lambda: msp.status()[0], 5, 0.05)
                            channels[4] = 1000
                            assert until(lambda: not msp.status()[0], 5, 0.05)
                            disarmed = True
                            break
                        time.sleep(0.05)
                    if not ready:
                        failure = "readiness did not clear before simulation deadline"
            except Exception as exc:  # noqa: BLE001 -- retain every cold-boot result
                failure = repr(exc)
            finally:
                # Drain any final MSP acknowledgement while firmware time is
                # still advancing; then stop the physics owner.
                if rc is not None:
                    rc.stop()
                physics.halt.set()
                if physics.ident is not None:
                    physics.join(2)
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
        phase = re.search(
            r"initial_phase_remaining=(-?\d+) period=(\d+) guard=(\d+)",
            (directory / "firmware.log").read_text(),
        )
        report = {
            "trial": trial,
            "qualified": ready
            and disarmed
            and not failure
            and not physics.error
            and rc is not None
            and not rc.error,
            "failure": failure,
            "physics_error": physics.error,
            "rc_error": rc.error if rc else "not started",
            "simulation_s": physics.sim_time,
            "wall_s": time.monotonic() - started,
            "packets": physics.packets,
            "maximum_roundtrip_s": physics.maximum_roundtrip_s,
            "initial_phase_remaining_period_guard": list(map(int, phase.groups()))
            if phase
            else None,
            "status": samples,
        }
        (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        trials.append(report)
        print(
            json.dumps({k: v for k, v in report.items() if k != "status"}), flush=True
        )
    changed = [
        p
        for p, h in hashes.items()
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h
    ]
    report = {
        "scope": "Actual cold-boot readiness, arming and disarming under a held upright FDM state; no flight dynamics or physical hardware",
        "qualified_trials": sum(bool(t["qualified"]) for t in trials),
        "trials": trials,
        "changed_inputs": changed,
        "hashes": hashes,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "eeprom", "flightstack-sitl", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--maximum-sim-s", type=float, default=8)
    parser.add_argument("--port-offset", type=int, default=3600)
    args = parser.parse_args()
    result = run(args)
    raise SystemExit(
        int(bool(result["changed_inputs"]) or result["qualified_trials"] != args.trials)
    )
