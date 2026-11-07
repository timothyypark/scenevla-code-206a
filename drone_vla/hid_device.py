"""SDL joystick discovery and reference-style, disarmed calibration prompts."""

import os
import select
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from drone_vla.hid_calibration import CHANNELS, Calibration


class Device:
    def __init__(self, name: str) -> None:
        os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
        os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
        import pygame

        self.pg: Any = pygame
        pygame.display.init()
        pygame.joystick.init()
        pygame.event.pump()
        devices = [
            pygame.joystick.Joystick(i) for i in range(pygame.joystick.get_count())
        ]
        matches = [
            device
            for device in devices
            if name.casefold() in device.get_name().casefold()
        ]
        assert len(matches) == 1, (
            f"Expected one device matching {name!r}; found {[d.get_name() for d in devices]}. Connect USB Joystick/HID mode or use --device."
        )
        self.joystick: Any = matches[0]
        self.identity: dict[str, Any] = {
            "name": self.joystick.get_name(),
            "guid": self.joystick.get_guid(),
            "instance_id": self.joystick.get_instance_id(),
            "axes": self.joystick.get_numaxes(),
            "buttons": self.joystick.get_numbuttons(),
            "sdl_version": pygame.get_sdl_version(),
            "pygame_version": pygame.version.ver,
        }
        self.connected = True

    def read(self) -> tuple[list[float], list[int]]:
        for event in self.pg.event.get():
            if (
                event.type == self.pg.JOYDEVICEREMOVED
                and event.instance_id == self.identity["instance_id"]
            ):
                self.connected = False
        assert self.connected, "Transmitter disconnected; reconnect and validate again"
        return (
            [self.joystick.get_axis(i) for i in range(self.identity["axes"])],
            [self.joystick.get_button(i) for i in range(self.identity["buttons"])],
        )

    def close(self) -> None:
        self.joystick.quit()


def console_line() -> str:
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.readline().strip().lower() or "enter"
    return ""


def sample_prompt(
    device: Device, prompt: str
) -> tuple[str, list[tuple[list[float], list[int]]]]:
    print(
        f"\n{prompt}\nPress Enter when ready; s + Enter skips optional switches.",
        flush=True,
    )
    samples = []
    while True:
        samples.append(device.read())
        # Keep the most recent sweep, rather than growing forever at a prompt.
        samples = samples[-6000:]
        command = console_line()
        if command:
            return command, samples
        if len(samples) % 20 == 0:
            axes, buttons = samples[-1]
            print(
                "\rAxes "
                + " ".join(f"{i}:{v:+.2f}" for i, v in enumerate(axes))
                + f" buttons {buttons}   ",
                end="",
                flush=True,
            )
        time.sleep(0.01)


def verify(device: Device, calibration: Calibration) -> dict[str, Any]:
    calibration.validate_device(
        device.identity["name"], device.identity["axes"], device.identity["buttons"]
    )
    print(
        "Disarmed validation: no armed commands are sent. Mode 2: left throttle/yaw, right pitch/roll."
    )
    for name, direction in (
        ("roll", "RIGHT"),
        ("pitch", "FORWARD"),
        ("yaw", "RIGHT"),
        ("throttle", "UP"),
    ):
        _, samples = sample_prompt(device, f"Hold {name.upper()} fully {direction}.")
        value = calibration.read_sample(*samples[-1])["sticks"][name]
        assert value > 0.8, (
            f"{name} positive direction/end point is wrong ({value:.2f}); inspect or recalibrate"
        )
        _, samples = sample_prompt(
            device, f"Hold {name.upper()} at the opposite endpoint."
        )
        value = calibration.read_sample(*samples[-1])["sticks"][name]
        assert value < (0.1 if name == "throttle" else -0.8), (
            f"{name} negative endpoint is wrong ({value:.2f})"
        )
    for name in ("arm", "reset"):
        if name in calibration.switches:
            _, samples = sample_prompt(
                device, f"Put {name.upper()} switch ON (simulation remains disarmed)."
            )
            assert calibration.read_sample(*samples[-1])["switches"][name], (
                f"{name} switch polarity/mapping is wrong"
            )
    if "preset" in calibration.switches:
        _, samples = sample_prompt(device, "Move PRESET through every position.")
        positions = {calibration.read_sample(*sample)["preset"] for sample in samples}
        assert positions == set(range(calibration.switches["preset"].positions)), (
            "Preset switch did not reach every calibrated position"
        )
    _, samples = sample_prompt(
        device,
        "Center roll/pitch/yaw, throttle LOW, ARM and RESET OFF. Confirm these are the correct controls.",
    )
    recent = [calibration.read_sample(*sample) for sample in samples[-20:]]
    assert len(recent) >= 10, "Hold resting controls steady before confirming"
    assert all(
        s["sticks"]["throttle"] <= 0.05
        and all(abs(s["sticks"][n]) <= 0.08 for n in ("roll", "pitch", "yaw"))
        and not s["switches"].get("arm", False)
        and not s["switches"].get("reset", False)
        for s in recent
    ), "Resting controls are not centered/disarmed"
    return {
        "device": device.identity,
        "calibration_sha256": calibration.digest,
        "calibration": calibration.data,
        "live_verified_wall": time.monotonic(),
    }


def calibrate(device: Device, path: Path) -> None:
    assert not path.exists(), (
        "Choose a new --calibration path; existing calibrations are never overwritten"
    )
    print("Mode 2: LEFT throttle/yaw; RIGHT pitch/roll. All output remains disarmed.")
    _, samples = sample_prompt(
        device, "Center roll/pitch/yaw, throttle DOWN, switches DISARMED."
    )
    rest, rest_buttons = samples[-1]
    axes: dict[str, Any] = {}
    switches: dict[str, Any] = {}
    used: set[int] = set()
    for name in ("throttle", "yaw", "pitch", "roll"):
        _, samples = sample_prompt(
            device, f"Move ONLY {name.upper()} through its FULL range several times."
        )
        lows = [min(sample[0][i] for sample in samples) for i in range(len(rest))]
        highs = [max(sample[0][i] for sample in samples) for i in range(len(rest))]
        index = max(
            (i for i in range(len(rest)) if i not in used),
            key=lambda i: highs[i] - lows[i],
        )
        assert highs[index] - lows[index] >= 0.5, f"Insufficient {name} movement"
        direction = {
            "throttle": "UP",
            "yaw": "RIGHT",
            "pitch": "FORWARD",
            "roll": "RIGHT",
        }[name]
        _, hold = sample_prompt(device, f"Hold {name.upper()} fully {direction}.")
        midpoint = (
            (highs[index] + lows[index]) / 2 if name == "throttle" else rest[index]
        )
        axes[name] = {
            "axis": index,
            "min": lows[index],
            "max": highs[index],
            "invert": hold[-1][0][index] < midpoint,
        }
        if name != "throttle":
            axes[name]["center"] = rest[index]
        used.add(index)
    for name in ("arm", "preset", "reset"):
        prompt = (
            "Move RATE PRESET through all positions; finish in FIRST/LOW position."
            if name == "preset"
            else f"Hold {name.upper()} switch/button ON. Optional: s to skip."
        )
        command, samples = sample_prompt(device, prompt)
        if command == "s":
            continue
        candidates = []
        for i in range(len(rest)):
            if i not in used:
                span = (
                    max(s[0][i] for s in samples) - min(s[0][i] for s in samples)
                    if name == "preset"
                    else abs(samples[-1][0][i] - rest[i])
                )
                candidates.append((span, "axis", i))
        if name != "preset":
            candidates.extend(
                (2.0 if samples[-1][1][i] != rest_buttons[i] else 0.0, "button", i)
                for i in range(len(rest_buttons))
            )
        movement, kind, index = max(candidates)
        assert movement >= 0.3, f"No {name} control detected"
        on = samples[-1][0][index] if kind == "axis" else 2 * samples[-1][1][index] - 1
        off = rest[index] if kind == "axis" else 2 * rest_buttons[index] - 1
        invert = on < off
        descriptor: dict[str, Any] = {
            "kind": kind,
            "index": index,
            "invert": invert,
            "threshold": (on + off) / 2 * (-1 if invert else 1),
        }
        if name == "preset":
            low, high = (
                min(s[0][index] for s in samples),
                max(s[0][index] for s in samples),
            )
            positions = (
                3
                if any(abs(s[0][index] - (low + high) / 2) < 0.15 for s in samples)
                else 2
            )
            descriptor = {
                "kind": kind,
                "index": index,
                "positions": positions,
                "invert": on > (low + high) / 2,
            }
        switches[name] = descriptor
        if kind == "axis":
            used.add(index)
        sample_prompt(device, f"Return {name.upper()} to its normal OFF/LOW position.")
    data = {
        "device_name": device.identity["name"],
        "verified": True,
        "mode": 2,
        "axes": {name: axes[name] for name in CHANNELS},
        "switches": switches,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create protects existing user data even if another process wrote it.
    with path.open("x") as stream:
        yaml.safe_dump(data, stream, sort_keys=False)
    print(f"Saved {path}. Live validation is required before flight.")
