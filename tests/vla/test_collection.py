"""Actual RC transport, Betaflight, PhysX, splat rendering and saved episodes."""

import json
import os
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from sim.transport import IDLE, Datagram

from drone_vla.inspect import validate

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    os.environ.get("RUN_VLA_GPU") != "1",
    reason="Opt-in real Isaac contact/render integration",
)
def test_scene_contacts_and_visual_insertion(tmp_path: Path) -> None:
    import cv2

    with (tmp_path / "scene.log").open("w") as log:
        result = subprocess.run(
            [
                str(ROOT / "scripts/run_vla.sh"),
                "--preview",
                "--headless",
                "--validate-physics",
                "--smoke-seconds",
                "1",
                "--output",
                str(tmp_path),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=180,
            check=False,
        )
    assert result.returncode == 0, (tmp_path / "scene.log").read_text()
    checks = json.loads((tmp_path / "physics_checks.json").read_text())
    assert len(checks["raycasts"]) == 8
    assert all(value["contact_force_n"] > 0 for value in checks["drops"].values())
    assert checks["mass_kg"] == pytest.approx(1.625)
    for name, expected in (("christmas_dog", 1.524), ("christmas_dino", 1.0668)):
        size = checks["object_sizes"][name]
        assert size["visual_max_span_m"] == pytest.approx(expected)
        assert 0.95 * expected < size["collision_max_span_m"] <= expected + 1e-6
    with_objects = cv2.imread(str(tmp_path / "inspection_both.png"))
    without = cv2.imread(str(tmp_path / "inspection_without_objects.png"))
    assert with_objects is not None and without is not None
    assert with_objects.std() > 10
    assert np.mean(abs(with_objects.astype(float) - without)) > 1, (
        "Inserted objects must change the rendered view"
    )


@pytest.mark.skipif(
    os.environ.get("RUN_VLA_GPU") != "1",
    reason="Opt-in real Isaac GPU/SITL integration",
)
def test_repeated_flight_collision_reset_and_recording(tmp_path: Path) -> None:
    ipc = Datagram(19410, 19411)
    frame = IDLE.copy()
    sample: dict = {}
    log_path = tmp_path / "simulator.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [
                str(ROOT / "scripts/run_vla.sh"),
                "--headless",
                "--output",
                str(tmp_path / "run"),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "SIM_STATE_PORT": "19410",
                "SIM_COMMAND_PORT": "19411",
                "PYTHONUNBUFFERED": "1",
            },
        )

        def wait(
            predicate: Callable[[], bool], timeout: float = 30, reset: bool = False
        ) -> None:
            nonlocal sample
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                ipc.send({"rc": frame, "reset": reset})
                sample = ipc.receive() or sample
                if predicate():
                    return
                assert process.poll() is None, log_path.read_text()
                time.sleep(0.01)
            pytest.fail(f"Last state: {sample}\n{log_path.read_text()}")

        try:
            wait(lambda: bool(sample), timeout=150)
            for cycle in range(3):
                wait(
                    lambda: sample["phase"] == "waiting" and not sample["arming_flags"],
                    reset=cycle > 0,
                )
                frame[4] = 1800
                wait(lambda: sample["armed"])
                frame[2] = 1400
                if cycle == 1:
                    frame[0] = 1550
                wait(lambda: sample["position"][2] > 0.55)
                assert np.max(sample["motors"]) > 0
                if cycle == 1:
                    assert sample["rates"][0] > 0, (
                        "Positive RC roll must roll the physical body positively"
                    )
                frame[:] = IDLE
                wait(lambda: sample["phase"] == "ended" and not sample["armed"])
            wait(
                lambda: sample["phase"] == "waiting" and not sample["arming_flags"],
                reset=True,
            )
            frame[4] = 1800
            wait(lambda: sample["armed"])
            frame[2] = 1600
            wait(lambda: sample["phase"] == "ended" and not sample["armed"])
            frame[:] = IDLE
            wait(
                lambda: sample["phase"] == "waiting" and not sample["arming_flags"],
                reset=True,
            )
            frame[4] = 1800
            wait(lambda: sample["armed"])
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and sample["phase"] != "ended":
                sample = ipc.receive() or sample
                time.sleep(0.01)
            assert sample["phase"] == "ended" and not sample["armed"]
            process.send_signal(signal.SIGINT)
            assert process.wait(timeout=30) == 0, log_path.read_text()
            report = json.loads((tmp_path / "run/session.json").read_text())
            assert report["error"] == "" and report["disarmed_at_exit"], report
            assert [e["outcome"] for e in report["episodes"]] == ["disarmed"] * 3 + [
                "collision",
                "rc_timeout",
            ]
            for folder in sorted((tmp_path / "run").glob("episode_*")):
                if (
                    json.loads((folder / "summary.json").read_text())["outcome"]
                    == "rc_timeout"
                ):
                    continue
                assert validate(folder)["valid"]
                data = np.load(folder / "telemetry.npz")
                assert len(data["t_sim"]) > 2 and np.all(np.diff(data["t_sim"]) > 0)
                assert np.max(data["motors"]) > 0 and np.max(data["velocity"][:, 2]) > 0
                frames = [
                    json.loads(line)
                    for line in (folder / "frames.jsonl").read_text().splitlines()
                ]
                assert frames, folder
                for item in frames:
                    assert (folder / item["image"]).is_file()
                    assert np.asarray(item["T_world_camera_optical"]).shape == (4, 4)
        finally:
            ipc.close()
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                process.wait(timeout=30)
