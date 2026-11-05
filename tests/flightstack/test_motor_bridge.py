"""Exercise motor-to-motion and bridge dropout boundaries together."""

import os
import time
from pathlib import Path

import numpy as np
import pytest
from sim.transport import IDLE, Commands, Datagram

from flightstack_sim.numeric import NumericPlant

ROOT = Path(os.environ["FLIGHTSTACK_ROOT"])
HARDWARE = ROOT / "calibrations/aigp_drone691460/dynamics/archer_b2_hw.yaml"


def test_numeric_motors_produce_free_fall_hover_and_roll() -> None:
    plant = NumericPlant(HARDWARE, np.array([0.0, 0.0, 10.0]), 0.0, 0.001)
    for _ in range(100):
        plant.step(np.zeros(4))
    assert plant.v[2] == pytest.approx(-0.981, rel=0.02)
    assert np.linalg.norm(plant.w) == 0
    assert (
        np.linalg.norm(plant.specific_force) < 0.3
    )  # drag is the only nongravitational force
    model = plant.model
    command = 0.07 + 0.93 * (model.mass * model.gravity / 4 - model.minimum) / (
        model.maximum - model.minimum
    )
    for _ in range(1000):
        plant.step(np.full(4, command))
    assert abs(plant.specific_force[2] - model.gravity) < 0.3
    for _ in range(10):
        plant.step(
            np.array([command - 0.02, command - 0.02, command + 0.02, command + 0.02])
        )
    assert plant.w[0] > 0 and abs(plant.w[1]) < 1e-8
    assert np.linalg.norm(plant.state().orientation) == pytest.approx(1.0)


def test_bridge_dropout_disarms_instead_of_holding_last_throttle() -> None:
    receiver = Datagram(0, 9)
    sender = Datagram(0, receiver.socket.getsockname()[1])
    commands = Commands()
    try:
        assert commands.current(0) == IDLE
        sender.send({"rc": [1510, 1500, 1400, 1500, 1800]})
        received = {}
        deadline = time.monotonic() + 1
        while not received and time.monotonic() < deadline:
            received = receiver.receive()
            time.sleep(0.001)
        commands.update(received["rc"], 1.0)
        assert commands.current(1.1)[2:5] == [1400, 1500, 1800]
        assert commands.current(1.21) == IDLE
        with pytest.raises(AssertionError):
            commands.update([1500, 1500, 65535, 1500, 1800], 2.0)
    finally:
        sender.close()
        receiver.close()


@pytest.mark.parametrize("warning_only", [False, True])
def test_firmware_adapter_stale_input_policy_preserves_explicit_stop(
    monkeypatch, tmp_path, warning_only
) -> None:
    from flightstack_sim import firmware as module

    fc = module.Firmware(
        tmp_path / "unused", tmp_path, False, warning_only=warning_only
    )
    frames = []

    class Port:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def set_rc(self, frame):
            frames.append(frame)

    monkeypatch.setattr(module, "Msp", lambda _: Port())
    monkeypatch.setattr(fc.halt, "wait", lambda _: fc.halt.set())
    command = [1510, 1500, 1300, 1500, 1800]
    fc.commands.update(command, time.monotonic() - 1.0)
    fc.stream_rc()
    assert frames[0][:5] == (command if warning_only else IDLE[:5])
    assert frames[-1] == IDLE  # explicit stream stop remains explicit disarm
    fc.last_motor_at = time.monotonic() - 1.0
    if warning_only:
        np.testing.assert_array_equal(fc.exchange(*fc.sensor), np.zeros(4))
    else:
        with pytest.raises(AssertionError, match="Stale Betaflight motor"):
            fc.exchange(*fc.sensor)
