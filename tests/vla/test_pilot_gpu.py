"""Actual SITL/PhysX response and the configurable single-camera recording path."""

import json
import os
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from drone_vla.inspect import validate
from drone_vla.transport import IDLE, Publisher

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    os.environ.get("RUN_VLA_GPU") != "1",
    reason="Opt-in actual Isaac GPU/SITL compatibility flight",
)
def test_pilot_camera_rates_and_three_axis_signs(tmp_path: Path) -> None:
    publisher = Publisher("keyboard", 19510, 19511)
    frame = IDLE.copy()
    state: dict = {}
    with (tmp_path / "simulator.log").open("w") as log:
        process = subprocess.Popen(
            [
                str(ROOT / "scripts/run_vla.sh"),
                "--headless",
                "--pilot-camera",
                "--hfov",
                "115",
                "--uptilt",
                "20",
                "--rates-config",
                "configs/vla/open_drone_rates.yaml",
                "--output",
                str(tmp_path / "run"),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "SIM_STATE_PORT": "19510",
                "SIM_COMMAND_PORT": "19511",
                "PYTHONUNBUFFERED": "1",
            },
        )

        def wait(
            predicate: Callable[[], bool], timeout: float = 20, reset: bool = False
        ) -> None:
            nonlocal state
            deadline = time.monotonic() + timeout
            first = True
            while time.monotonic() < deadline:
                publisher.send(frame, reset=reset and first)
                first = False
                state = publisher.receive() or state
                if predicate():
                    return
                assert process.poll() is None, (tmp_path / "simulator.log").read_text()
                time.sleep(0.01)
            pytest.fail(
                f"Last state: {state}\n{(tmp_path / 'simulator.log').read_text()}"
            )

        try:
            wait(lambda: bool(state), timeout=150)
            assert state["rate_profile"]["name"] == "default"
            # High-throttle arming is rejected without killing the simulator.
            frame[2], frame[4] = 1500, 1800
            wait(lambda: "Arm rejected" in state["warning"])
            assert not state["armed"]
            frame[:] = IDLE
            wait(lambda: state["throttle_percent"] == 0)
            signs = []
            for channel, body_axis, sign in ((0, 0, 1), (1, 1, 1), (3, 2, -1)):
                wait(
                    lambda: state["phase"] == "waiting" and not state["arming_flags"],
                    reset=bool(signs),
                )
                frame[4] = 1800
                wait(lambda: state["armed"])
                frame[2], frame[channel] = 1400, 1550
                wait(lambda: state["stamp"] >= 0.15)
                assert state["rates"][body_axis] * sign > 0.02, state
                signs.append(
                    {
                        "channel": channel,
                        "body_axis": body_axis,
                        "rates": state["rates"],
                        "stamp": state["stamp"],
                    }
                )
                frame[:] = IDLE
                wait(lambda: state["phase"] == "ended" and not state["armed"])
            (tmp_path / "rc_sign_tests.json").write_text(json.dumps(signs, indent=2))
            process.send_signal(signal.SIGINT)
            assert process.wait(timeout=30) == 0
            report = json.loads((tmp_path / "run/session.json").read_text())
            assert not report["error"] and report["disarmed_at_exit"]
            for episode in sorted((tmp_path / "run").glob("episode_*")):
                assert validate(episode)["valid"]
                manifest = json.loads((episode / "manifest.json").read_text())
                assert manifest["camera"]["hfov_deg"] == 115
                assert manifest["camera"]["uptilt_deg"] == 20
                assert (
                    manifest["camera"]["scope"]
                    == "configurable_synthetic_pilot_camera_not_hardware_calibration"
                )
                frames = [
                    json.loads(line)
                    for line in (episode / "frames.jsonl").read_text().splitlines()
                ]
                assert all(frame["camera"]["hfov_deg"] == 115 for frame in frames)
                data = np.load(episode / "telemetry.npz")
                assert np.all(np.diff(data["input_seq"]) >= 0)
        finally:
            publisher.close()
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                process.wait(timeout=30)
