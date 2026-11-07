"""Real private Betaflight process: profile readback, RC routing and failsafe."""

import json
import os
import time
from hashlib import sha256
from pathlib import Path

import pytest
from bf_sitl import runtime

from drone_vla.rates import configure, reference_profile
from drone_vla.transport import IDLE, Publisher, Receiver
from flightstack_sim.firmware import Firmware

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    os.environ.get("RUN_VLA_SITL") != "1",
    reason="Opt-in real Betaflight process (shared SITL ports)",
)
def test_profiles_rc_transport_and_firmware_watchdog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BF_SITL_SRC", str(ROOT / "external/betaflight"))
    packaged = sha256(runtime.packaged_eeprom().read_bytes()).hexdigest()
    receiver = Receiver(port=0)
    publisher = Publisher("keyboard", 0, receiver.socket.getsockname()[1])
    reports = []
    try:
        with Firmware(runtime.elf(), tmp_path / "sitl", False) as firmware:
            baseline = configure(firmware.monitor, {})
            for name, expected in (
                ("default", [7, 7, 7]),
                ("pro", [20, 20, 15]),
                ("max", [25, 25, 20]),
                ("bf_classic", [100, 100, 100]),
            ):
                reference = reference_profile(
                    ROOT / "configs/vla/open_drone_rates.yaml", name
                )
                report = configure(firmware.monitor, reference)
                assert report["effective"]["rc_rates"] == expected
                assert (
                    report["effective"]["deadband"]
                    == report["effective"]["yaw_deadband"]
                    == 2
                )
                assert report["effective"]["throttle_mid"] == 50
                assert report["effective"]["throttle_expo"] == 0
                assert report["setpoint_comparison"]["max_difference_dps"] < 1e-8
                full_roll = next(
                    row
                    for row in report["setpoint_comparison"]["rows"]
                    if row["axis"] == "roll" and row["stick"] == 1
                )
                assert full_roll["configuration_derived_dps"] == pytest.approx(
                    {"default": 670, "pro": 670, "max": 1000, "bf_classic": 200 / 0.3}[
                        name
                    ]
                )
                reports.append(report)
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                publisher.send(IDLE)
                receiver.receive()
                firmware.commands.update(
                    receiver.current(time.monotonic()), receiver.sample_at
                )
                if not firmware.status()[1]:
                    break
                time.sleep(0.02)
            assert not firmware.flags, firmware.flags
            armed = [1510, 1490, 1000, 1520, 1800, 1000, 1000, 1000]
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                publisher.send(armed)
                receiver.receive()
                firmware.commands.update(
                    receiver.current(time.monotonic()), receiver.sample_at
                )
                if firmware.status()[0]:
                    break
                time.sleep(0.01)
            assert firmware.armed, firmware.flags
            # MSP RC readback is internal RPYT order, unlike input AETR.
            assert firmware.monitor.rc()[:5] == [1510, 1490, 1520, 1000, 1800]
            with pytest.raises(AssertionError, match="disarmed"):
                configure(firmware.monitor, {})
            time.sleep(0.35)
            assert not firmware.status()[0], (
                "Independent firmware RC streamer must expire stale commands"
            )
            assert firmware.received > 0 and firmware.rc_packets > 0
            (tmp_path / "profile_comparison.json").write_text(
                json.dumps({"baseline": baseline, "profiles": reports}, indent=2)
            )
        assert firmware.disarmed_at_exit
        assert sha256(runtime.packaged_eeprom().read_bytes()).hexdigest() == packaged
    finally:
        publisher.close()
        receiver.close()
