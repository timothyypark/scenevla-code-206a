"""Real composed-scene PhysX, rendering and firmware gate-contact integration."""

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from drone_vla.gates import Layout
from drone_vla.inspect import validate
from drone_vla.transport import IDLE, Publisher

ROOT = Path(__file__).resolve().parents[2]
LAYOUT = ROOT / "configs/vla/gate_layouts/nighttime_pvc_practice.yaml"
pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_VLA_GPU") != "1",
    reason="Requires real Isaac/PhysX and GPU rendering",
)


@pytest.mark.parametrize("debug", [False, True], ids=["visual", "collision_guides"])
def test_gate_passage_impacts_and_rendering(tmp_path: Path, debug: bool) -> None:
    with (tmp_path / "simulator.log").open("w") as log:
        result = subprocess.run(
            [
                str(ROOT / "scripts/run_vla.sh"),
                "--headless",
                "--preview",
                "--validate-physics",
                *(["--debug-collisions"] if debug else []),
                "--smoke-seconds",
                "1",
                "--gate-layout",
                str(LAYOUT),
                "--output",
                str(tmp_path),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=240,
            check=False,
        )
    assert result.returncode == 0, (tmp_path / "simulator.log").read_text()
    report = json.loads((tmp_path / "physics_checks.json").read_text())["gates"]
    assert report["gravity_restored"]
    views = json.loads((tmp_path / "gate_views.json").read_text())
    assert set(report["instances"]) == {"stacked_01", "stacked_02"}
    for name, instance in report["instances"].items():
        assert instance["static_after_impacts_and_reset"]
        assert len(instance["raycasts"]) == 5
        assert len(instance["archer_trajectories"]) == 5
        assert all(item["passed"] for item in instance["archer_trajectories"].values())
        assert views[name]["changed_pixels_over_20"] > 1000
        assert (tmp_path / f"inspection_{name}_colliders.png").is_file()
        if not debug:
            lighting = views[name]
            # Allow subpixel/TAA variation, but reject relighting the splats or
            # illuminating other geometry. Masks come from projected colliders.
            assert lighting["background_light_difference_mean"] < 0.5
            assert lighting["background_light_difference_p99"] <= 2
            assert lighting["outside_gate_light_difference_mean"] < 1
            assert lighting["outside_gate_light_difference_p99"] <= 8
            assert min(lighting["gate_median_rgb"]) >= 150
            assert max(lighting["gate_rgb_p90"]) < 245
            assert (
                np.mean(lighting["gate_rgb_p90"]) - np.mean(lighting["gate_rgb_p10"])
            ) > 20
            assert lighting["gate_shadow_difference_mean"] > 1
            assert (
                np.mean(lighting["gate_median_rgb"])
                > np.mean(lighting["gate_lights_off_median_rgb"]) + 40
            )
            assert (tmp_path / f"inspection_{name}_detail.png").is_file()


def test_firmware_gate_contact_disarm_and_reset(tmp_path: Path) -> None:
    publisher = Publisher("external", 19710, 19711)
    frame = IDLE.copy()
    state: dict = {}
    log_path = tmp_path / "simulator.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "tests/vla/fixtures/gate_contact.py"),
                "--output",
                str(tmp_path / "run"),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    map(
                        str,
                        [
                            ROOT,
                            ROOT / "external/flightstack/sitl",
                            ROOT / "external/flightstack/src/control",
                            ROOT / "external/flightstack/src/sim",
                            ROOT
                            / "external/flightstack/src/interfaces/betaflight/betaflight_control",
                        ],
                    )
                ),
                "BF_SITL_SRC": str(ROOT / "external/betaflight"),
                "SIM_STATE_PORT": "19710",
                "SIM_COMMAND_PORT": "19711",
                "PYTHONUNBUFFERED": "1",
            },
        )

        def wait(
            predicate: Callable[[], bool], timeout: float = 25, reset: bool = False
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
                assert process.poll() is None, log_path.read_text()
                time.sleep(0.01)
            pytest.fail(f"Last state: {state}\n{log_path.read_text()}")

        try:
            wait(lambda: bool(state), timeout=150)
            for cycle in range(2):
                wait(
                    lambda: state["phase"] == "waiting" and not state["arming_flags"],
                    reset=cycle > 0,
                )
                frame[4] = 1800
                wait(lambda: state["armed"])
                frame[2] = 1100
                wait(lambda: state["phase"] == "ended" and not state["armed"])
                frame[:] = IDLE
            # Finish at the reset fixture and check the real stage after two contacts.
            wait(
                lambda: state["phase"] == "waiting" and not state["arming_flags"],
                reset=True,
            )
            process.send_signal(signal.SIGINT)
            assert process.wait(timeout=45) == 0, log_path.read_text()
        finally:
            publisher.close()
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                process.wait(timeout=45)
    run = tmp_path / "run"
    report = json.loads((run / "session.json").read_text())
    assert not report["error"] and report["disarmed_at_exit"]
    assert [episode["outcome"] for episode in report["episodes"]] == [
        "collision",
        "collision",
    ]
    poses = json.loads((run / "gate_contact_fixture.json").read_text())
    assert poses["before"] == poses["after"]
    expected = Layout.read(LAYOUT)
    for episode in sorted(run.glob("episode_*")):
        assert validate(episode)["valid"]
        manifest = json.loads((episode / "manifest.json").read_text())
        assert manifest["gate_layout"]["layout_sha256"] == expected.digest
        assert len(manifest["gate_layout"]["instances"]) == 2
        events = [
            json.loads(line)
            for line in (episode / "events.jsonl").read_text().splitlines()
        ]
        contact = next(event for event in events if event["event"] == "collision")
        assert contact["physics_contact"] and not contact["net_boundary"]
        # The contact is over the shared rail, well away from floor/decorations.
        gate = expected.gates[0]
        local = np.linalg.inv(gate.matrix) @ np.r_[contact["position"], 1]
        assert abs(local[0]) < 0.15 and abs(local[1]) < 0.15
        # Actual compound contact geometry is smaller than the conservative
        # layout envelope. Bound the contact above the 1.199 m rail center.
        assert 1.199 < local[2] < 1.4
