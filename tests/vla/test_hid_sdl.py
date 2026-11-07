"""Actual SDL virtual joystick -> device reader -> calibration -> UDP.

This tests SDL hotplug/event handling, not a physical USB radio or human mapping.
Run in tools/hid's isolated environment.
"""

import ctypes
from pathlib import Path

import pytest
import yaml

from drone_vla.hid_calibration import CHANNELS, Calibration, pwm
from drone_vla.hid_device import Device, calibrate, verify
from drone_vla.transport import IDLE, Publisher, Receiver


def test_sdl_virtual_transmitter_hotplug_and_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pg = pytest.importorskip(
        "pygame", reason="Use uv run --project tools/hid python -m pytest"
    )
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
    pg.display.init()
    pg.joystick.init()
    libraries = Path(pg.__file__).parent.parent / "pygame_ce.libs"
    library = next(libraries.glob("libSDL2-2-*.so.*"))
    sdl = ctypes.CDLL(str(library))
    sdl.SDL_JoystickAttachVirtual.argtypes = [ctypes.c_int] * 4
    sdl.SDL_JoystickAttachVirtual.restype = ctypes.c_int
    sdl.SDL_JoystickOpen.argtypes = [ctypes.c_int]
    sdl.SDL_JoystickOpen.restype = ctypes.c_void_p
    sdl.SDL_JoystickSetVirtualAxis.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int16,
    ]
    sdl.SDL_JoystickSetVirtualButton.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint8,
    ]
    sdl.SDL_JoystickClose.argtypes = [ctypes.c_void_p]
    index = sdl.SDL_JoystickAttachVirtual(1, 6, 2, 0)
    assert index >= 0
    handle = sdl.SDL_JoystickOpen(index)
    device = Device("Virtual")
    receiver = Receiver(port=0)
    publisher = Publisher("hid", 0, receiver.socket.getsockname()[1])
    try:
        path = tmp_path / "calibration.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "mode": 2,
                    "device_name": device.identity["name"],
                    "verified": True,
                    "axes": {
                        name: {"axis": i, "min": -1, "center": 0, "max": 1}
                        for i, name in enumerate(CHANNELS)
                    },
                    "switches": {
                        "arm": {"kind": "button", "index": 0},
                        "preset": {"kind": "axis", "index": 5, "positions": 3},
                    },
                }
            )
        )
        calibration = Calibration.read(path)
        calibration.validate_device(device.identity["name"], 6, 2)
        with pytest.raises(AssertionError, match="Device differs"):
            calibration.validate_device("Wrong transmitter", 6, 2)
        publisher.send(IDLE)
        receiver.receive()
        for i, value in enumerate((16384, -16384, -32768, 32767, 0, 0)):
            assert sdl.SDL_JoystickSetVirtualAxis(handle, i, value) == 0
        assert sdl.SDL_JoystickSetVirtualButton(handle, 0, 1) == 0
        sdl.SDL_JoystickUpdate()
        sample = calibration.read_sample(*device.read())
        publisher.send(pwm(sample["sticks"], sample["switches"]["arm"]), sample=sample)
        packet = receiver.receive()
        assert packet["rc"][:5] == [1750, 1250, 1000, 2000, 1800]
        assert sample["preset"] == 1

        # Exercise the guided wizard against real SDL samples. Only the human
        # prompt interaction is scripted; the saved YAML is read back unmodified.
        def prompt(
            selected: Device, message: str
        ) -> tuple[str, list[tuple[list[float], list[int]]]]:
            values = [0, 0, -32768, 0, 0, -32768]
            buttons = [0, 0]
            selected_axis = next(
                (i for i, name in enumerate(CHANNELS) if name.upper() in message), -1
            )
            changes: list[int] = []
            if message.startswith("Move ONLY"):
                changes = [-32768, 32767, 0]
            elif message.startswith("Hold") and selected_axis >= 0:
                positive = -32768 if selected_axis == 1 else 32767
                changes = [(-positive - 1) if "opposite" in message else positive]
            elif "PRESET" in message:
                selected_axis, changes = 5, [-32768, 0, 32767, -32768]
            elif message.startswith(("Hold ARM", "Put ARM")):
                buttons[0] = 1
            elif message.startswith(("Hold RESET", "Put RESET")):
                buttons[1] = 1
            samples = []
            for value in changes or [0]:
                if changes:
                    values[selected_axis] = value
                for i, raw in enumerate(values):
                    assert sdl.SDL_JoystickSetVirtualAxis(handle, i, raw) == 0
                for i, raw in enumerate(buttons):
                    assert sdl.SDL_JoystickSetVirtualButton(handle, i, raw) == 0
                sdl.SDL_JoystickUpdate()
                samples.extend(selected.read() for _ in range(20))
            return "enter", samples

        monkeypatch.setattr("drone_vla.hid_device.sample_prompt", prompt)
        generated = tmp_path / "guided.yaml"
        calibrate(device, generated)
        original = generated.read_bytes()
        guided = Calibration.read(generated)
        assert guided.axes["pitch"].invert
        assert guided.switches["preset"].positions == 3
        evidence = verify(device, guided)
        assert evidence["calibration_sha256"] == guided.digest
        assert generated.read_bytes() == original
        with pytest.raises(AssertionError, match="never overwritten"):
            calibrate(device, generated)
        assert sdl.SDL_JoystickDetachVirtual(index) == 0
        with pytest.raises(AssertionError, match="disconnected"):
            device.read()
        publisher.send(IDLE)
        assert receiver.receive()["rc"] == IDLE
        # A fresh instance is distinct, and must undergo the live validation again.
        replacement_index = sdl.SDL_JoystickAttachVirtual(1, 6, 2, 0)
        replacement = Device("Virtual")
        assert replacement.identity["instance_id"] != device.identity["instance_id"]
        replacement.close()
        sdl.SDL_JoystickDetachVirtual(replacement_index)
    finally:
        publisher.close()
        receiver.close()
        device.close()
        sdl.SDL_JoystickClose(handle)
        pg.quit()
