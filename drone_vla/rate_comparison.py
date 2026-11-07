"""Offline mathematical comparison only. Never imported by the RC mapper.

Independently expressed from the documented Actual/Betaflight rate parameters.
Firmware targets here are derived from live configuration, not measured FC
setpoint telemetry; actual signed body responses are tested separately.
"""

import math
from typing import Any


def target(
    stick: float, kind: str, center: float, maximum: float, expo: float
) -> float:
    magnitude = abs(stick)
    if kind == "actual":
        value = center * magnitude + max(0, maximum - center) * (
            (1 - expo) * magnitude**2 + expo * magnitude**6
        )
    else:
        sensitivity = center + 14.54 * max(0, center - 2)
        value = (
            200
            * sensitivity
            * ((1 - expo) * magnitude + expo * magnitude**4)
            / max(0.01, 1 - maximum * magnitude)
        )
    return math.copysign(min(1998, value), stick)


def compare(reference: dict[str, Any], effective: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for i, name in enumerate(("roll", "pitch", "yaw")):
        profile = reference["profile"]
        axis = profile[name]
        actual = profile["type"] == "actual"
        center = axis["center_dps"] if actual else axis["rc_rate"]
        maximum = axis["max_dps"] if actual else axis["super_rate"]
        deadband = reference["yaw_deadband" if name == "yaw" else "deadband"]
        fc_deadband = effective["yaw_deadband" if name == "yaw" else "deadband"]
        for raw in (-1, -0.75, -0.5, -0.1, 0, 0.1, 0.5, 0.75, 1):
            normalized = math.copysign(
                max(0, abs(raw) * 500 - deadband) / (500 - deadband), raw
            )
            pwm = round(1500 + raw * 500)
            encoded = math.copysign(
                max(0, abs(pwm - effective["midrc"]) - fc_deadband)
                / (500 - fc_deadband),
                pwm - effective["midrc"],
            )
            wanted = target(
                normalized, profile["type"], center, maximum, axis.get("expo", 0)
            )
            scale = 10 if effective["type"] == "actual" else 0.01
            represented = target(
                encoded,
                effective["type"],
                effective["rc_rates"][i] * scale,
                effective["super_rates"][i] * scale,
                effective["expo"][i] / 100,
            )
            represented = max(
                -effective["rate_limits"][i],
                min(effective["rate_limits"][i], represented),
            )
            rows.append(
                {
                    "axis": name,
                    "stick": raw,
                    "pwm": pwm,
                    "reference_dps": wanted,
                    "configuration_derived_dps": represented,
                    "difference_dps": represented - wanted,
                }
            )
    return {
        "scope": "Static curves from verified configuration, before RC smoothing; not sampled firmware setpoints",
        "rows": rows,
        "max_difference_dps": max(abs(row["difference_dps"]) for row in rows),
    }
