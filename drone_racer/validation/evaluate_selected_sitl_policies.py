# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Run actual Betaflight trials only after the common screen freezes actors."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in [
        "selection",
        "snapshot",
        "firmware",
        "eeprom",
        "flightstack-sitl",
        "numeric",
        "python",
        "output",
    ]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--port-offset", type=int, default=4000)
    parser.add_argument("--cpus", nargs="+", type=int, default=[2, 4, 18, 20])
    parser.add_argument("--launch-deadline", default="2026-09-20T16:30:00+00:00")
    args = parser.parse_args()
    output, snapshot = args.output.resolve(), args.snapshot.resolve()
    output.mkdir(parents=True, exist_ok=False)
    deadline = datetime.fromisoformat(args.launch_deadline)
    assert deadline.tzinfo is not None
    scenarios = [
        ("gate0", ["--start", "approach", "--gate", "0"]),
        ("gate1", ["--start", "approach", "--gate", "1"]),
        ("gate2", ["--start", "approach", "--gate", "2"]),
        ("handoff", ["--start", "handoff"]),
        ("handoff_20_8v", ["--start", "handoff", "--voltage", "20.8"]),
        ("handoff_observed_lag", ["--start", "handoff", "--response", "observed"]),
    ]
    write(
        output / "schedule.json",
        {
            "declared_utc": datetime.now(timezone.utc).isoformat(),
            "selection": str(args.selection.resolve()),
            "snapshot": str(snapshot),
            "launch_deadline": deadline.isoformat(),
            "scenarios": scenarios,
            "seed": 20260922,
            "duration_limit_s": 90,
            "port_offset": args.port_offset,
            "cpu_affinity": args.cpus,
            "numpy_madvise_hugepage": "1",
            "runner_sha256": digest(Path(__file__)),
            "limits": [
                "Four fixed starts are the primary actual-SITL comparison. The two additional handoff conditions are model-sensitivity diagnostics declared before actor selection.",
                "20.8 V comes from source E28, outside frozen 22–25 V DR. Observed lag is the separately retained motor hypothesis. Neither outcome changes actor selection.",
                "Actual firmware with ideal simulated estimation and analytic collision termination; no physical flight qualification.",
            ],
        },
    )
    while not args.selection.exists() and datetime.now(timezone.utc) < deadline:
        time.sleep(10)
    if not args.selection.exists():
        write(
            output / "not_started.json",
            {"reason": "No frozen actor selection before deadline."},
        )
        return
    selection = json.loads(args.selection.read_text())
    selection_hash = digest(args.selection)
    write(output / "selection.json", selection)
    pending = [
        (actor, name, extra)
        for name, extra in scenarios
        for actor in selection["selected"]
    ]
    results = []
    os.sched_setaffinity(0, set(args.cpus))
    environment = {
        **os.environ,
        "PYTHONPATH": f"{args.numeric.resolve()}:{args.flightstack_sitl.resolve()}:{snapshot}",
        "NUMPY_MADVISE_HUGEPAGE": "1",
    }
    while pending and datetime.now(timezone.utc) < deadline:
        actor, scenario, extra = pending.pop(0)
        screen = Path(actor["screen_report"])
        assert digest(screen) == actor["screen_sha256"]
        assert digest(Path(actor["checkpoint"])) == actor["checkpoint_sha256"]
        assert digest(args.selection) == selection_hash
        exported = screen.parent / "actor_normalized.pt"
        assert (
            digest(exported) == json.loads(screen.read_text())["hashes"][str(exported)]
        )
        name = f"{actor['arm']}_{scenario}"
        directory = output / name
        command = [
            "uv",
            "run",
            "--no-project",
            "--python",
            str(args.python.resolve()),
            "python",
            "-u",
            str(snapshot / "drone_racer/interfaces/evaluate_sitl_policy.py"),
            "--actor",
            str(exported),
            "--model",
            str(snapshot / "docs/validation_20260920/motor_response_candidate.json"),
            "--source",
            str(args.firmware.resolve()),
            "--eeprom",
            str(args.eeprom.resolve()),
            "--flightstack-sitl",
            str(args.flightstack_sitl.resolve()),
            "--output",
            str(directory),
            "--duration",
            "90",
            "--seed",
            "20260922",
            "--port-offset",
            str(args.port_offset),
            *extra,
        ]
        row = {
            "arm": actor["arm"],
            "step": actor["step"],
            "scenario": scenario,
            "output": str(directory),
            "started_utc": datetime.now(timezone.utc).isoformat(),
        }
        write(
            output / f"{name}_command.json",
            {
                **row,
                "command": command,
                "cwd": str(snapshot),
                "actor_sha256": digest(exported),
                "selection_sha256": selection_hash,
                "actual_cpu_affinity": sorted(os.sched_getaffinity(0)),
            },
        )
        with (output / f"{name}.log").open("w") as log:
            process = subprocess.run(
                command,
                cwd=snapshot,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        row.update(
            exit_code=process.returncode,
            finished_utc=datetime.now(timezone.utc).isoformat(),
        )
        report_path = directory / "report.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
            row.update(
                {
                    key: report[key]
                    for key in [
                        "transport_completed",
                        "gates",
                        "course_completed",
                        "policy_termination",
                        "simulated_s",
                        "failure",
                        "changed_inputs",
                        "command_envelope",
                    ]
                }
            )
            row["report_sha256"] = digest(report_path)
        results.append(row)
        write(output / "progress.json", results)
        print(json.dumps(row), flush=True)
    write(output / "not_started.json", pending)
    write(output / "completed.json", results)
    assert digest(args.selection) == selection_hash
    assert all(
        row["exit_code"] == 0
        and row.get("transport_completed", False)
        and not row["changed_inputs"]
        for row in results
    )


if __name__ == "__main__":
    main()
