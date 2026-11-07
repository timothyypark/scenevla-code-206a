"""SITL-only rate configuration via Betaflight 4.4.3 MSP, never stick processing.

Settings are applied to RAM in a private simulator process. No EEPROM save,
PID edits, physical serial endpoint, or external rate controller is used.
"""

import json
import math
import struct
from hashlib import sha256
from pathlib import Path
from typing import Any

import yaml


def fingerprint(value: dict[str, Any]) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def reference_profile(path: Path, selected: str = "") -> dict[str, Any]:
    data = yaml.safe_load(path.read_bytes())
    rates = data["rates"]
    name = selected or rates["default_preset"]
    result = {
        "name": name,
        "profile": rates["presets"][name],
        "deadband": rates.get("rc_deadband", 0),
        "yaw_deadband": rates.get("yaw_deadband", 0),
        "throttle": rates.get("throttle", {"mid": 0.5, "expo": 0.0}),
        "preset_cycle": rates.get("preset_cycle", [name]),
        "source_sha256": sha256(path.read_bytes()).hexdigest(),
    }
    encode_profile(result, bytes(23))
    return result


def quantize(value: float, scale: float, low: int, high: int) -> int:
    assert math.isfinite(value) and low <= value * scale <= high, (
        "Rate parameter outside firmware range"
    )
    return round(value * scale)


def encode_profile(reference: dict[str, Any], baseline: bytes) -> bytes:
    assert len(baseline) == 23, "Expected MSP API 1.45 RC tuning layout"
    profile = reference["profile"]
    assert profile["type"] in ("actual", "betaflight"), (
        "Only Actual and Betaflight rates are supported"
    )
    actual = profile["type"] == "actual"
    channels = [profile[name] for name in ("roll", "pitch", "yaw")]
    centers = [
        quantize(
            float(c["center_dps"] if actual else c["rc_rate"]),
            0.1 if actual else 100,
            0,
            255,
        )
        for c in channels
    ]
    maxima = [
        quantize(
            float(c["max_dps"] if actual else c["super_rate"]),
            0.1 if actual else 100,
            0,
            255 if actual else 99,
        )
        for c in channels
    ]
    expos = [quantize(float(c.get("expo", 0)), 100, 0, 100) for c in channels]
    if actual:
        assert all(
            maximum >= center for maximum, center in zip(maxima, centers, strict=True)
        )
    throttle = reference["throttle"]
    mid = quantize(float(throttle["mid"]), 100, 0, 100)
    expo = quantize(float(throttle["expo"]), 100, 0, 100)
    data = bytearray(baseline)
    data[:14] = bytes(
        [
            centers[0],
            expos[0],
            *maxima,
            0,
            mid,
            expo,
            0,
            0,
            expos[2],
            centers[2],
            centers[1],
            expos[1],
        ]
    )
    data[14:16] = bytes([0, 100])  # no throttle limit; retain measured plant authority
    data[16:22] = struct.pack("<3H", 1998, 1998, 1998)
    data[22] = 3 if actual else 0
    for key in ("deadband", "yaw_deadband"):
        quantize(float(reference[key]), 1, 0, 32 if key == "deadband" else 100)
    return bytes(data)


def read_profile(port: Any) -> dict[str, Any]:
    identity = port.identity()
    assert identity == ("BTFL", (4, 4, 3), (1, 45)), f"Unexpected firmware: {identity}"
    data = port.request(111)
    assert len(data) == 23
    deadband = port.request(125)
    rx = port.request(44)
    return {
        "firmware": identity,
        "slot": port.request(150)[14],
        "type": {0: "betaflight", 3: "actual"}.get(data[22], str(data[22])),
        "rc_rates": [data[0], data[12], data[11]],
        "super_rates": list(data[2:5]),
        "expo": [data[1], data[13], data[10]],
        "throttle_mid": data[6],
        "throttle_expo": data[7],
        "throttle_limit": list(data[14:16]),
        "rate_limits": list(struct.unpack_from("<3H", data, 16)),
        "deadband": deadband[0],
        "yaw_deadband": deadband[1],
        "rx_map": list(port.request(64)),
        "rx_config_hex": rx.hex(),
        "midrc": struct.unpack_from("<H", rx, 3)[0],
        "mincheck": struct.unpack_from("<H", rx, 5)[0],
        "rc_smoothing": {
            "enabled": bool(rx[31]),
            "setpoint_hz": rx[25],
            "feedforward_hz": rx[26],
            "auto_factor": rx[30],
        },
        "fpv_camera_angle": rx[22],
        "arm_modes": port.mode_ranges(),
        "tuning_hex": data.hex(),
    }


def configure(port: Any, reference: dict[str, Any]) -> dict[str, Any]:
    assert port.sock is not None and port.sock.getpeername()[0] == "127.0.0.1", (
        "Only local simulated Betaflight is supported"
    )
    assert not port.status()[0], "Rate changes require disarmed SITL"
    baseline = read_profile(port)
    report: dict[str, Any] = {
        "baseline": baseline,
        "name": "archer_baseline",
        "reference": reference,
        "locked": True,
        "reference_hash": fingerprint(reference),
    }
    if reference:
        desired = encode_profile(reference, bytes.fromhex(baseline["tuning_hex"]))
        port.request(204, desired)
        deadband = bytearray(port.request(125))
        deadband[:2] = bytes(
            [round(reference["deadband"]), round(reference["yaw_deadband"])]
        )
        port.request(218, bytes(deadband))
        assert port.request(111) == desired, "Rate configuration readback differs"
        assert port.request(125) == bytes(deadband), "Deadband readback differs"
        report["name"] = reference["name"]
    report["effective"] = read_profile(port)
    if reference:
        from drone_vla.rate_comparison import compare

        report["setpoint_comparison"] = compare(reference, report["effective"])
    report["limitations"] = [
        "Rate profile is locked until simulator restart; transmitter preset changes are not applied.",
        "Actual rate resolution is 10 deg/s; expo and throttle parameters have 1 percent resolution.",
        "Betaflight mincheck, throttle lookup quantization, RC smoothing and the measured aircraft differ from the reference simulator.",
        "MSP configuration equality does not establish physical response or pilot acceptance.",
    ]
    return report
