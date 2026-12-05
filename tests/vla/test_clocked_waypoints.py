"""Exercise a full hold and pause with the private packet-clocked flight controller."""

import os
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
