"""Exercise a full hold and pause with the private packet-clocked flight controller."""

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from betaflight_control.rc_mapper import RcMapper
from control.geometric import GeometricController, Setpoint

from flightstack_sim.clocked_firmware import ClockedFirmware
from flightstack_sim.flight import configuration
from flightstack_sim.numeric import NumericPlant


@pytest.mark.skipif(
    os.environ.get("RUN_VLA_SITL") != "1", reason="Private loopback firmware"
)
def test_simulated_hover_survives_wall_clock_pause(tmp_path: Path) -> None:
    hardware = Path("hardware/archer_b2.yaml")
    cfg, mapper_cfg, _, _ = configuration(Path("external/flightstack"), hardware)
    control, mapper = GeometricController(cfg), RcMapper(mapper_cfg)
    start = np.array([0.0, 0.0, 0.61])
    plant = NumericPlant(hardware, start, -2.0, 0.0025)
    ref = Setpoint(start, np.zeros(3), -2.0)
    binary = Path("outputs/waypoint_tools/betaflight/obj/main/betaflight_SITL.elf")
    errors = []
    with ClockedFirmware.open(binary, tmp_path / "fc", offset=5600) as fc:
        fc.prepare(plant)
        for i in range(200):
            if i == 100:
                ticks, stamp = fc.ticks, plant.t
                time.sleep(0.5)
                assert (ticks, stamp) == (fc.ticks, plant.t)
            cmd = control.compute_command(plant.state(), ref)
            rc = mapper.map_command(cmd.collective_thrust, cmd.body_rates)
            fc.control_cycle(plant, [*rc[:4], 1800, 1000, 1000, 1000], flying=True)
            assert fc.armed
            errors.append(np.linalg.norm(plant.p - start))
        fc.disarm(plant)
    assert max(errors) < 0.2, max(errors)


@pytest.mark.skipif(
    os.environ.get("RUN_VLA_SITL") != "1", reason="Private loopback firmware"
)
@pytest.mark.parametrize("timeout,success", [(5.0, True), (0.01, False)])
def test_recorded_episode_follows_gate_or_times_out(
    tmp_path: Path, timeout: float, success: bool
) -> None:
    output = tmp_path / "episode"
    result = subprocess.run(
        [
            "scripts/run_vla_inference.sh",
            "numeric",
            "--mode",
            "pause",
            "--delay",
            "0.05",
            "--timeout",
            str(timeout),
            "--port-offset",
            "5750",
            "--output",
            str(output),
        ],
        check=False,
        timeout=90,
    )
    report = json.loads((output / "report.json").read_text())
    assert (
        (result.returncode == 0)
        == report["passed"]
        == report["task_success"]
        == success
    )
    assert report["disarmed"] and not report["collision"]
    if success:
        assert report["accepted"] == 10
        assert [p["opening"] for p in report["passages"]] == ["lower"]
        assert 0 < report["max_hover_error_m"] < 0.15
    else:
        assert report["reason"] == "inference timeout"
        assert report["accepted"] == 0 and report["requests"] == 1
