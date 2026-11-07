"""Calibration -> raw samples -> PWM -> real UDP -> pinned command watchdog."""

import json
import time
from pathlib import Path

import pytest
import yaml
from sim.transport import Commands, Datagram

from drone_vla.hid_calibration import Calibration, pwm
from drone_vla.transport import IDLE, Publisher, Receiver


@pytest.fixture
def calibration_path(tmp_path: Path) -> Path:
    path = tmp_path / "calibration.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "device_name": "Test transmitter",
                "verified": True,
                "mode": 2,
                "axes": {
                    "roll": {"axis": 0, "min": -0.9, "center": 0.1, "max": 0.9},
                    "pitch": {
                        "axis": 1,
                        "min": -1,
                        "center": 0,
                        "max": 1,
                        "invert": True,
                    },
                    "throttle": {"axis": 2, "min": -1, "max": 1, "invert": True},
                    "yaw": {"axis": 3, "min": -1, "center": 0, "max": 1},
                },
                "switches": {
                    "arm": {"kind": "axis", "index": 4, "threshold": 0},
                    "reset": {"kind": "button", "index": 0, "invert": True},
                    "preset": {"kind": "axis", "index": 5, "positions": 3},
                },
            }
        )
    )
    return path


def test_calibration_roundtrip_udp_and_watchdog(calibration_path: Path) -> None:
    original = calibration_path.read_bytes()
    calibration = Calibration.read(calibration_path)
    calibration.validate_device("Test transmitter", 6, 1)
    receiver = Receiver(port=0)
    sender = Publisher("hid", 0, receiver.socket.getsockname()[1])
    try:
        sender.send(IDLE)
        receiver.receive()
        for raw, expected in (
            ([0.9, -1, -1, 1, 1, 1], [2000, 2000, 2000, 2000, 1800]),
            ([-0.9, 1, 1, -1, 1, -1], [1000, 1000, 1000, 1000, 1800]),
            ([0.1, 0, 0, 0, 1, 0], [1500, 1500, 1500, 1500, 1800]),
        ):
            sample = calibration.read_sample(raw, [1])
            sender.send(pwm(sample["sticks"], sample["switches"]["arm"]), sample=sample)
            packet = receiver.receive()
            assert packet["rc"][:5] == expected
            commands = Commands()
            commands.update(packet["rc"], packet["sample_wall"])
            assert commands.current(time.monotonic()) == packet["rc"]
            assert commands.current(packet["sample_wall"] + 0.201) == IDLE
            assert not sample["switches"]["reset"]
        assert calibration_path.read_bytes() == original
        assert calibration.read_sample([0, 0, 1, 0, -1, 0], [0])["switches"]["reset"]
        assert [
            calibration.read_sample([0, 0, 1, 0, -1, v], [0])["preset"]
            for v in (-1, 0, 1)
        ] == [0, 1, 2]
    finally:
        sender.close()
        receiver.close()


def test_drain_ownership_events_and_reconnection() -> None:
    receiver = Receiver(port=0)
    sender = Publisher("keyboard", 0, receiver.socket.getsockname()[1])
    other = Publisher("hid", 0, receiver.socket.getsockname()[1])
    armed = [1500, 1500, 1000, 1500, 1800, 1000, 1000, 1000]
    try:
        sender.send(IDLE)
        receiver.receive()
        for value in range(1500, 1550):
            sender.send([value, *armed[1:]])
        other.send(IDLE)
        packet = receiver.receive()
        assert packet["rc"][0] == 1549 and receiver.owner == sender.identity
        assert receiver.counts["superseded"] >= 49 and receiver.counts["competing"] == 1
        sender.send(IDLE, reset=True)
        sender.send(armed)
        packet = receiver.receive()
        assert packet["stop"] and packet["reset"] and packet["rc"] == IDLE
        sender.send(armed)
        assert receiver.receive()["rc"] == IDLE  # new ARM-off observation is mandatory
        sender.send(IDLE)
        receiver.receive()
        sender.send(armed)
        assert receiver.receive()["rc"] == armed
        time.sleep(0.21)
        assert receiver.current(time.monotonic()) == IDLE
        sender.send(armed)
        assert receiver.receive()["rc"] == IDLE
        other.send(IDLE)
        receiver.receive()
        assert receiver.owner == sender.identity
        sender.close()
        receiver.receive()
        other.send(IDLE)
        receiver.receive()
        assert receiver.owner == other.identity
    finally:
        if sender.socket.fileno() >= 0:
            sender.close()
        other.close()
        receiver.close()


def test_replay_stale_malformed_and_legacy_datagrams() -> None:
    receiver = Receiver(port=0)
    legacy = Datagram(0, receiver.socket.getsockname()[1])
    publisher = Publisher("keyboard", 0, receiver.socket.getsockname()[1])
    try:
        legacy.send({"rc": IDLE})
        assert receiver.receive()["rc"] == IDLE
        legacy.send({"rc": IDLE, "release": True})
        receiver.receive()
        packet = publisher.send(IDLE)
        receiver.receive()
        publisher.socket.sendto(json.dumps(packet).encode(), publisher.destination)
        assert not receiver.receive()
        packet.update(seq=packet["seq"] + 1, sample_wall=time.monotonic() - 1)
        publisher.socket.sendto(json.dumps(packet).encode(), publisher.destination)
        assert not receiver.receive()
        for malformed in (b"{", b"[]", b'{"rc":[1500,1500,1000,1500,NaN]}'):
            publisher.socket.sendto(malformed, publisher.destination)
        receiver.receive()
        assert receiver.counts["rejected"] == 4 and receiver.counts["stale"] == 1
    finally:
        legacy.close()
        publisher.close()
        receiver.close()


@pytest.mark.parametrize("change", ["center", "index", "finite", "range", "duplicate"])
def test_invalid_calibration_cannot_reach_publisher(
    calibration_path: Path, change: str
) -> None:
    data = yaml.safe_load(calibration_path.read_text())
    axis = data["axes"]["roll"]
    if change == "center":
        axis["center"] = 2
    elif change == "index":
        axis["axis"] = -1
    elif change == "finite":
        axis["max"] = float("nan")
    elif change == "range":
        axis["max"] = axis["min"]
    else:
        axis["axis"] = 1
    calibration_path.write_text(yaml.safe_dump(data))
    with pytest.raises(AssertionError):
        Calibration.read(calibration_path)
