"""Standalone SDL transmitter adapter; no Isaac or ROS imports."""

import argparse
import json
import signal
import time
from pathlib import Path
from typing import Any

from drone_vla.hid_calibration import Calibration, pwm
from drone_vla.hid_device import Device, calibrate, console_line, verify
from drone_vla.rates import fingerprint, reference_profile
from drone_vla.transport import IDLE, Publisher


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calibration", type=Path, default=Path("config/calibration.yaml")
    )
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument(
        "--device",
        default="Zorro",
        help="Unique SDL name substring for guided calibration",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read inputs without opening the command socket",
    )
    parser.add_argument("--show-raw", action="store_true")
    parser.add_argument("--show-status", action="store_true")
    parser.add_argument("--rates-config", type=Path)
    parser.add_argument("--rate-profile", default="")
    parser.add_argument("--hz", type=int, choices=range(50, 101), default=100)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/vla_hid") / time.strftime("%Y%m%d_%H%M%S"),
    )
    args = parser.parse_args()
    assert not args.rate_profile or args.rates_config, (
        "--rate-profile requires --rates-config"
    )
    if args.calibrate:
        device = Device(args.device)
        try:
            calibrate(device, args.calibration)
        finally:
            device.close()
        return
    calibration = Calibration.read(args.calibration)
    reference = (
        reference_profile(args.rates_config, args.rate_profile)
        if args.rates_config
        else {}
    )
    expected_profile = fingerprint(reference)
    publisher = None if args.dry_run else Publisher("hid")
    device: Device | None = None
    validated = False
    metadata: dict[str, Any] = {}
    state: dict[str, Any] = {}
    stopped = False
    keyboard_arm = last_arm = last_reset = False
    saw_low = False
    next_status = next_open = 0.0
    deadline = previous = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)

    def stop(signum: int, frame: object) -> None:
        nonlocal stopped
        stopped = True

    previous_handlers = {
        s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)
    }
    print(
        "v + Enter: validate before flight; r: reset; a: arm toggle if no ARM switch; d: disarm; q: quit."
    )
    if reference:
        print(
            f"Requested rate profile: {reference['name']}. Preset switch is locked until simulator restart."
        )
    try:
        with (args.output / "inputs.jsonl").open("w") as log:
            while not stopped:
                now = time.monotonic()
                command = console_line()
                if command == "q":
                    break
                if device is None and now >= next_open:
                    try:
                        device = Device(calibration.data["device_name"])
                        calibration.validate_device(
                            device.identity["name"],
                            device.identity["axes"],
                            device.identity["buttons"],
                        )
                        print(
                            f"Connected: {device.identity}; press v + Enter to validate."
                        )
                    except AssertionError as exc:
                        if device is not None:
                            device.close()
                        device = None
                        print(str(exc))
                        next_open = now + 2
                sample: dict[str, Any] = {}
                frame, reset = IDLE.copy(), False
                status = "disconnected" if device is None else "connected_unverified"
                if device is not None:
                    try:
                        sample = calibration.read_sample(*device.read())
                        if command == "v" and not state.get("armed", False):
                            validated, saw_low, keyboard_arm = False, False, False
                            metadata = verify(device, calibration)
                            metadata["reference_rates"] = reference
                            (args.output / "calibration_check.json").write_text(
                                json.dumps(metadata, indent=2)
                            )
                            validated = True
                            sample = calibration.read_sample(*device.read())
                            now = time.monotonic()
                            deadline = now
                        switches, sticks = sample["switches"], sample["sticks"]
                        if command == "a" and "arm" not in calibration.switches:
                            keyboard_arm = not keyboard_arm
                        arm = switches.get("arm", keyboard_arm)
                        if not arm:
                            saw_low = True
                        if command in ("d", "r"):
                            keyboard_arm, saw_low = False, False
                        requested_reset = switches.get("reset", False)
                        reset = (
                            requested_reset and not last_reset or command == "r"
                        ) and not arm
                        if state.get("phase") == "ended":
                            saw_low = False
                        profile_ok = (
                            not reference
                            or state.get("rate_profile", {}).get("reference_hash")
                            == expected_profile
                        )
                        server_fresh = now - state.get("wall", float("-inf")) < 0.2
                        if validated:
                            status = "disarmed_ready"
                            if (
                                arm
                                and not last_arm
                                and (
                                    sticks["throttle"] > 0.05
                                    or not profile_ok
                                    or not server_fresh
                                )
                            ):
                                saw_low = False
                            active = (
                                saw_low
                                and arm
                                and profile_ok
                                and server_fresh
                                and command not in ("d", "r")
                            )
                            frame = pwm(sticks, active)
                            status = "armed" if state.get("armed") else status
                            if not server_fresh:
                                status, saw_low = "failsafe", False
                            if state.get("phase") == "ended":
                                status = "reset_ready" if not arm else "episode_ended"
                        last_arm, last_reset = arm, requested_reset
                    except (AssertionError, IndexError, device.pg.error) as exc:
                        print(f"Input stopped: {exc}")
                        device.close()
                        device, validated, saw_low = None, False, False
                        metadata = {}
                        frame = IDLE.copy()
                packet = {
                    "sample": sample,
                    "input_state": status,
                    "sample_interval_s": now - previous,
                }
                previous = now
                if publisher is not None:
                    if (
                        state.get("verification_wall", 0)
                        != metadata.get("live_verified_wall", 0)
                        or state.get("owner") != publisher.identity
                    ):
                        packet["metadata"] = metadata
                    packet = publisher.send(frame, reset=reset, **packet)
                    reply = publisher.receive()
                    if reply:
                        state = reply
                else:
                    packet.update(rc=frame, sample_wall=now)
                log.write(json.dumps(packet, allow_nan=False) + "\n")
                if now >= next_status:
                    log.flush()
                    if args.show_status or args.show_raw or args.dry_run:
                        display = sample if args.show_raw else sample.get("sticks", {})
                        print(
                            f"{status} {display} RC={frame[:5]} simulator={state.get('phase', 'unavailable')} rates={state.get('rate_profile', {}).get('name', 'unconfirmed')}"
                        )
                    next_status = now + 0.5
                deadline += 1 / args.hz
                deadline = max(deadline, time.monotonic())
                time.sleep(max(0, deadline - time.monotonic()))
    finally:
        if publisher is not None:
            publisher.close()
        if device is not None:
            device.close()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
