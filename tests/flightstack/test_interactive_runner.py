"""Actual process signals, UDP commands, and Betaflight cleanup without a GPU renderer."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from bf_sitl import runtime
from sim.transport import IDLE, Datagram

ROOT = Path(os.environ["FLIGHTSTACK_ROOT"])


@pytest.mark.skipif(
    os.environ.get("RUN_FLIGHTSTACK_SITL") != "1",
    reason="Opt-in local firmware integration",
)
@pytest.mark.parametrize(
    "stop_signal,fly", [(signal.SIGINT, True), (signal.SIGTERM, False)]
)
def test_forwarded_shutdown_waits_for_firmware_report(tmp_path, stop_signal, fly):
    command = [
        sys.executable,
        "-m",
        "flightstack_sim",
        "--root",
        str(ROOT),
        "--output",
        str(tmp_path),
        "--firmware",
        str(runtime.elf()),
        "--controller",
        "ros",
        "--task",
        "hover",
        "--startup-timeout",
        "0.1",
        "--armed-idle-seconds",
        "0",
        "--duration",
        "30",
    ]
    supervisor = (
        "import sys,json; from flightstack_sim.isaac import wait_for_worker; "
        "sys.exit(wait_for_worker(json.loads(sys.argv[1])))"
    )
    paths = [
        Path(__file__).resolve().parents[2],
        *[
            ROOT / p
            for p in (
                "src/control",
                "src/sim",
                "src/ml",
                "src/interfaces/betaflight/betaflight_control",
                "sitl",
            )
        ],
    ]
    transport = Datagram(19310, 19311)
    frame = IDLE.copy()
    sample = {}
    with (tmp_path / "supervisor.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", supervisor, json.dumps(command)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "SIM_STATE_PORT": "19310",
                "SIM_COMMAND_PORT": "19311",
                "PYTHONPATH": ":".join(map(str, paths)),
            },
        )

        def wait(predicate, timeout=10.0):
            nonlocal sample
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                transport.send({"rc": frame})
                incoming = transport.receive()
                if incoming:
                    sample = incoming
                if predicate():
                    return
                assert process.poll() is None, (tmp_path / "supervisor.log").read_text()
                time.sleep(0.01)
            pytest.fail((tmp_path / "supervisor.log").read_text())

        try:
            wait(lambda: bool(sample))
            first = sample["stamp"]
            # Exceed startup-timeout while explicitly waiting, without starting motors.
            wait(lambda: sample["stamp"] > first + 0.5)
            assert not sample["armed"]
            if fly:
                wait(lambda: not sample["arming_flags"])
                frame[4] = 1800
                wait(lambda: sample["armed"])
                frame[2] = 1300
                wait(lambda: sample["released"])
                frame[:] = IDLE
                wait(lambda: not sample["armed"])
                # Wait until the runner records the commanded stop before interrupting.
                wait(
                    lambda: (
                        "requested disarm" in (tmp_path / "supervisor.log").read_text()
                    )
                )
            process.send_signal(stop_signal)
            assert process.wait(timeout=12) == 0, (
                tmp_path / "supervisor.log"
            ).read_text()
            report = json.loads((tmp_path / "flight.json").read_text())
            assert report["interrupted"] and report["disarmed_at_exit"]
            assert report["error"] == ""
            assert report["commanded_stops"] == int(fly)
            assert not report["passed"], (
                "Interrupted fixed-duration score must remain incomplete"
            )
            assert not runtime.listener() and not runtime.listener(runtime.TOOLS_PORT)
        finally:
            transport.close()
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=12)
