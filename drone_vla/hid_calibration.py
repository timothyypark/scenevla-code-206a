"""Independent reader for Open Drone Racing Sim's user calibration format.

No SDL, Isaac, rate curves or device selection happens in this module.
"""

import math
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import yaml

CHANNELS = ("roll", "pitch", "throttle", "yaw")


@dataclass(frozen=True)
class Axis:
    index: int
    low: float
    center: float
    high: float
    invert: bool
    throttle: bool

    def normalize(self, raw: float) -> float:
        assert math.isfinite(raw), "Nonfinite joystick axis"
        if self.throttle:
            value = min(1.0, max(0.0, (raw - self.low) / (self.high - self.low)))
            return 1 - value if self.invert else value
        scale = (
            self.high - self.center if raw >= self.center else self.center - self.low
        )
        value = min(1.0, max(-1.0, (raw - self.center) / scale))
        return -value if self.invert else value


@dataclass(frozen=True)
class Switch:
    kind: str
    index: int
    invert: bool
    threshold: float
    positions: int

    def value(self, axes: list[float], buttons: list[int]) -> float:
        value = axes[self.index] if self.kind == "axis" else 2 * buttons[self.index] - 1
        return -value if self.invert else value

    def on(self, axes: list[float], buttons: list[int]) -> bool:
        return self.value(axes, buttons) > self.threshold

    def position(self, axes: list[float], buttons: list[int]) -> int:
        value = self.value(axes, buttons)
        return max(0, min(self.positions - 1, int((value + 1) * self.positions / 2)))


@dataclass(frozen=True)
class Calibration:
    data: dict[str, Any]
    digest: str
    axes: dict[str, Axis]
    switches: dict[str, Switch]

    @classmethod
    def read(cls, path: Path) -> "Calibration":
        raw = path.read_bytes()
        data = yaml.safe_load(raw)
        assert isinstance(data, dict), "Calibration must be a YAML mapping"
        assert data.get("mode") == 2, "Expected a Mode 2 calibration"
        assert (
            isinstance(data.get("device_name"), str) and data["device_name"].strip()
        ), "Missing device_name"
        axes = {}
        for name in CHANNELS:
            item = data["axes"][name]
            index = item["axis"]
            assert type(index) is int and index >= 0, f"Invalid {name} axis index"
            low, high = float(item["min"]), float(item["max"])
            center = float(item.get("center", 0.0))
            assert all(math.isfinite(v) for v in (low, center, high)) and low < high, (
                f"Invalid {name} endpoints"
            )
            assert name == "throttle" or low < center < high, f"Invalid {name} center"
            assert type(item.get("invert", False)) is bool, f"Invalid {name} invert"
            axes[name] = Axis(
                index, low, center, high, item.get("invert", False), name == "throttle"
            )
        assert len({axis.index for axis in axes.values()}) == 4, (
            "Each stick needs a distinct axis"
        )
        switches = {}
        for name, item in (data.get("switches") or {}).items():
            kind, index = item.get("kind", "axis"), item["index"]
            threshold, positions = (
                float(item.get("threshold", 0)),
                item.get("positions", 2),
            )
            assert kind in ("axis", "button") and type(index) is int and index >= 0, (
                f"Invalid {name} switch"
            )
            assert math.isfinite(threshold) and -1 <= threshold <= 1, (
                f"Invalid {name} threshold"
            )
            assert type(positions) is int and positions in (2, 3), (
                f"Invalid {name} positions"
            )
            assert type(item.get("invert", False)) is bool, f"Invalid {name} invert"
            switches[name] = Switch(
                kind, index, item.get("invert", False), threshold, positions
            )
        return cls(data, sha256(raw).hexdigest(), axes, switches)

    def validate_device(self, name: str, axes: int, buttons: int) -> None:
        assert self.data["device_name"].casefold() in name.casefold(), (
            "Device differs from calibration"
        )
        assert all(axis.index < axes for axis in self.axes.values()), (
            "Calibration references missing axes"
        )
        assert all(
            sw.index < (axes if sw.kind == "axis" else buttons)
            for sw in self.switches.values()
        ), "Calibration references missing switches"

    def read_sample(self, axes: list[float], buttons: list[int]) -> dict[str, Any]:
        assert all(math.isfinite(v) and -1.001 <= v <= 1.001 for v in axes), (
            "Invalid SDL axis sample"
        )
        assert all(v in (0, 1) for v in buttons), "Invalid SDL button sample"
        sticks = {
            name: axis.normalize(axes[axis.index]) for name, axis in self.axes.items()
        }
        switches = {name: sw.on(axes, buttons) for name, sw in self.switches.items()}
        preset = self.switches.get("preset")
        return {
            "sticks": sticks,
            "switches": switches,
            "preset": preset.position(axes, buttons) if preset else -1,
            "raw_axes": axes,
            "raw_buttons": buttons,
        }


def pwm(sticks: dict[str, float], armed: bool) -> list[int]:
    """AETR raw sticks. Firmware owns expo, deadbands, rates and throttle curve."""
    assert all(math.isfinite(sticks[name]) for name in CHANNELS)
    values = []
    for name in CHANNELS:
        value = sticks[name]
        values.append(
            round(1000 + 1000 * min(1, max(0, value)))
            if name == "throttle"
            else round(1500 + 500 * min(1, max(-1, value)))
        )
    return [*values, 1800 if armed else 1000, 1000, 1000, 1000]
