# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Read a private SITL copy and compare control settings with blackbox headers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any


def headers(source: Path) -> dict[str, str]:
    result = {}
    with source.open("rb") as stream:
        for line in stream:
            if not line.startswith(b"H "):
                break
            key, value = line[2:].decode("ascii").strip().split(":", 1)
            result[key] = value.strip()
    assert "rollPID" in result
    return result


def header_settings(header: dict[str, str]) -> dict[str, str]:
    # Only compare scalar numeric settings with directly matched CLI names.
    settings = {k: v for k, v in header.items() if re.fullmatch(r"-?\d+", v)}
    # blackbox.c writes this header in hundredths of Hz, unlike the CLI.
    assert int(header["acc_lpf_hz"]) % 100 == 0
    settings["acc_lpf_hz"] = str(int(header["acc_lpf_hz"]) // 100)
    for axis in ["roll", "pitch", "yaw"]:
        for coefficient, value in zip(
            ["p", "i", "d"], header[f"{axis}PID"].split(","), strict=True
        ):
            settings[f"{coefficient}_{axis}"] = value
    for key, names in {
        "ff_weight": ["f_roll", "f_pitch", "f_yaw"],
        "d_min": ["d_min_roll", "d_min_pitch", "d_min_yaw"],
        "rc_rates": ["roll_rc_rate", "pitch_rc_rate", "yaw_rc_rate"],
        "rc_expo": ["roll_expo", "pitch_expo", "yaw_expo"],
        "rates": ["roll_srate", "pitch_srate", "yaw_srate"],
        "rate_limits": ["roll_rate_limit", "pitch_rate_limit", "yaw_rate_limit"],
        "dterm_lpf1_dyn_hz": ["dterm_lpf1_dyn_min_hz", "dterm_lpf1_dyn_max_hz"],
        "gyro_lpf1_dyn_hz": ["gyro_lpf1_dyn_min_hz", "gyro_lpf1_dyn_max_hz"],
    }.items():
        settings.update(zip(names, header[key].split(","), strict=True))
    return settings


def run(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["BF_SITL_PORT_OFFSET"] = str(args.port_offset)
    sys.path.insert(0, str(args.flightstack_sitl.resolve()))
    from bf_sitl import runtime
    from bf_sitl.fc import Cli, Msp

    assert runtime.listener() is None, "port belongs to another process"
    args.output.mkdir(parents=True, exist_ok=False)
    rundir = args.output.resolve() / "eeprom"
    rundir.mkdir()
    shutil.copyfile(args.eeprom, rundir / "eeprom.bin")
    environment = dict(
        os.environ,
        PYTHONPATH=str(args.flightstack_sitl.resolve()),
        BF_SITL_SRC=str(args.source.resolve()),
        BF_SITL_RUNDIR=str(rundir),
    )
    with (args.output / "firmware.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "bf_sitl", "run"],
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            assert runtime.wait_ready(timeout=10)
            if args.full_validation:
                from bf_sitl import validate

                assert (
                    validate.main(json_path=str(args.output / "validation.json")) == 0
                ), "firmware configuration validation failed"
                # The validator ends its FDM stream after confirming disarm.
                # Packet time is then paused; a fresh process is needed for a
                # subsequent standalone CLI audit. Do not call MSP here.
                return json.loads((args.output / "validation.json").read_text())
            with Msp(runtime.MSP) as msp:
                assert not msp.status()[0], "audit instance must be disarmed"
            with Cli(runtime.MSP) as cli:
                dump = cli.command("dump", timeout=20)
                version = cli.command("version")
                cli.leave()
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    (args.output / "dump.txt").write_text(dump + "\n")
    settings = dict(re.findall(r"^set ([a-z0-9_]+) = (.+)$", dump, flags=re.MULTILINE))
    comparisons = {}
    for source in sorted(args.blackbox.glob("*.bbl")):
        header = headers(source)
        expected = header_settings(header)
        differences, matches, unresolved = {}, {}, {}
        for key, value in expected.items():
            actual = settings.get(key)
            if actual is None or not re.fullmatch(r"-?\d+", actual):
                unresolved[key] = {"blackbox": value, "sitl": actual}
            elif actual == value:
                matches[key] = value
            else:
                differences[key] = {"blackbox": value, "sitl": actual}
        comparisons[source.stem] = {
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "firmware_revision": header.get("Firmware revision"),
            "differences": differences,
            "matches": matches,
            "unresolved_or_enum": unresolved,
        }
    report = {
        "scope": "historical recorded configuration versus current SITL export; absence from this comparison is not agreement",
        "sitl_version": version,
        "eeprom_sha256": hashlib.sha256(args.eeprom.read_bytes()).hexdigest(),
        "dump_sha256": hashlib.sha256(
            (args.output / "dump.txt").read_bytes()
        ).hexdigest(),
        "flights": comparisons,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flightstack-sitl", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--eeprom", type=Path, required=True)
    parser.add_argument("--blackbox", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port-offset", type=int, default=800)
    parser.add_argument("--full-validation", action="store_true")
    run(parser.parse_args())
