# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Screen declared checkpoints on one frozen nominal plant as they become ready."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--evaluation-snapshot", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument(
        "--arms", nargs="+", default=["clip_control", "preserve_nominal", "preserve_dr"]
    )
    parser.add_argument("--steps", nargs="+", type=int, default=[0, 32, 64, 96, 127])
    parser.add_argument("--deadline", default="2026-09-20T17:00:00+00:00")
    args = parser.parse_args()
    root = args.comparison.resolve()
    snapshot = args.evaluation_snapshot.resolve()
    output = root / "screens"
    output.mkdir(exist_ok=False)
    assert len(set(args.arms)) == len(args.arms)
    assert len(set(args.steps)) == len(args.steps) and min(args.steps) >= 0
    pending = [(arm, step) for step in args.steps for arm in args.arms]
    deadline = datetime.fromisoformat(args.deadline)
    assert deadline.tzinfo is not None
    (output / "schedule.json").write_text(
        json.dumps(
            {
                "pending": pending,
                "deadline": deadline.isoformat(),
                "evaluation_snapshot": str(snapshot),
                "seed": 20260921,
                "num_envs": 128,
                "source_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "started_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n"
    )
    results = []
    while pending and datetime.now(timezone.utc) < deadline:
        ready = [
            (arm, step, p)
            for arm, step in pending
            for p in (root / "checkpoints" / arm).glob(f"*/model_{step}.pt")
            if time.time() - p.stat().st_mtime > 5
        ]
        if not ready:
            time.sleep(10)
            continue
        memory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        if int(memory.splitlines()[0]) < 4000:
            time.sleep(10)
            continue
        arm, step, checkpoint = ready[0]
        directory = output / f"{arm}_{step}"
        command = [
            "uv",
            "run",
            "--no-project",
            "--python",
            str(args.python),
            "python",
            "-u",
            "drone_racer/validation/evaluate_physical_policy.py",
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(directory),
            "--num-envs",
            "128",
            "--seed",
            "20260921",
        ]
        inputs = {
            "command": command,
            "cwd": str(snapshot),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "started_utc": datetime.now(timezone.utc).isoformat(),
        }
        (output / f"{arm}_{step}_command.json").write_text(
            json.dumps(inputs, indent=2) + "\n"
        )
        with (output / f"{arm}_{step}.log").open("w") as log:
            result = subprocess.run(
                command,
                cwd=snapshot,
                env={
                    **os.environ,
                    "OMNI_KIT_ACCEPT_EULA": "YES",
                    "PYTHONPATH": str(snapshot),
                },
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        row = {
            "arm": arm,
            "checkpoint": step,
            "exit_code": result.returncode,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        report_path = directory / "report.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
            row.update(
                {
                    key: report[key]
                    for key in [
                        "mean_gates",
                        "completed",
                        "mean_reward",
                        "max_export_error",
                        "changed_inputs",
                    ]
                }
            )
        results.append(row)
        print(json.dumps(row), flush=True)
        (output / "progress.json").write_text(json.dumps(results, indent=2) + "\n")
        pending.remove((arm, step))
    (output / "remaining.json").write_text(json.dumps(pending, indent=2) + "\n")


if __name__ == "__main__":
    main()
