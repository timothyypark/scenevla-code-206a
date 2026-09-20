# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Derive a separate historical controller configuration from recorded evidence.

This does not assert that the current aircraft still has these settings, and
does not connect to it. Hardware-only and unresolved enum values stay explicit.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from drone_racer.interfaces.audit_sitl_configuration import header_settings, headers


def main(baseline: Path, dump: Path, recording: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    actual = dict(
        re.findall(r"^set ([a-z0-9_]+) = (.+)$", dump.read_text(), re.MULTILINE)
    )
    expected = header_settings(headers(recording))
    # Explicit CLI lookups checked against pinned Betaflight settings.c/pid.h.
    enums = {
        "tpa_mode": {"1": "D"},
        "iterm_relax": {"1": "RP"},
        "iterm_relax_type": {"1": "SETPOINT"},
        "rates_type": {"0": "BETAFLIGHT"},
        "simplified_pids_mode": {"1": "RPY"},
        "gyro_hardware_lpf": {"0": "NORMAL"},
    }
    for key in [
        "gyro_lpf1_type",
        "gyro_lpf2_type",
        "dterm_lpf1_type",
        "dterm_lpf2_type",
    ]:
        enums[key] = {"0": "PT1"}
    supported, unresolved = {}, {}
    for key, value in expected.items():
        current = actual.get(key)
        if current is None:
            unresolved[key] = {
                "recorded": value,
                "reason": "absent CLI setting or header-only metadata",
            }
        elif key in enums and value in enums[key]:
            supported[key] = enums[key][value]
        elif current in ("OFF", "ON") and value in ("0", "1"):
            supported[key] = ["OFF", "ON"][int(value)]
        elif re.fullmatch(r"-?\d+", current):
            supported[key] = value
        else:
            unresolved[key] = {
                "recorded": value,
                "sitl": current,
                "reason": "unresolved enum or required SITL hardware substitute",
            }
    lines = [
        "# Recorded blackbox control settings; separate historical profile.",
        "profile 2",
        "rateprofile 0",
    ]
    lines.extend(f"set {key} = {value}" for key, value in sorted(supported.items()))
    overlay = "\n".join(lines) + "\n"
    (output / "recorded_settings.bf.txt").write_text(overlay)
    source = baseline.read_text()
    assert source.count("batch end") == 1
    (output / "airframe_recorded.bf.txt").write_text(
        source.replace("batch end", overlay + "\nbatch end")
    )
    report = {
        "scope": "historical recorded-flight controller settings; not a current-aircraft configuration assertion",
        "sources": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [baseline, dump, recording]
        },
        "supported": supported,
        "changes_from_baseline_sitl": {
            k: {"before": actual[k], "recorded": v}
            for k, v in supported.items()
            if actual[k] != v
        },
        "unresolved": unresolved,
        "limits": [
            "SITL uses a virtual analog motor output and synthetic sensors; RPM filtering/dynamic idle and hardware sensor sampling are not reproduced",
            "Recorded gyro period 125 us and PID denominator 2 require timestep convergence checks; source configuration alone is not dynamic equivalence",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "supported_count": len(supported),
                "changes": report["changes_from_baseline_sitl"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.baseline, args.dump, args.recording, args.output)
