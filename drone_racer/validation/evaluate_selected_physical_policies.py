# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Freeze screen-based actor selection, then run the declared held-out suite.

Selection is written once before any held-out subprocess starts. Every result,
failure and deadline omission is retained; reserved timing never ranks actors.
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def select_actors(groups: list[tuple[Path, list[str], list[int]]]) -> dict:
    selected, missing = [], []
    for root, arms, steps in groups:
        progress_path = root / "screens/progress.json"
        progress = (
            json.loads(progress_path.read_text()) if progress_path.exists() else []
        )
        successful = {
            (row["arm"], row["checkpoint"])
            for row in progress
            if row["exit_code"] == 0 and not row.get("changed_inputs", ["missing"])
        }
        for arm in arms:
            eligible = []
            for step in steps:
                report_path = root / "screens" / f"{arm}_{step}" / "report.json"
                if (arm, step) not in successful:
                    missing.append({"arm": arm, "step": step})
                    continue
                report = json.loads(report_path.read_text())
                assert report["num_envs"] == 128 and report["seed"] == 20260921
                assert report["timing_role"] == "clean"
                assert not report["randomized_plant"] and not report["stochastic"]
                assert (
                    not report["changed_inputs"] and report["max_export_error"] < 1e-6
                )
                checkpoints = [Path(p) for p in report["hashes"] if p.endswith(".pt")]
                checkpoints = [
                    p for p in checkpoints if p.name != "actor_normalized.pt"
                ]
                assert len(checkpoints) == 1
                checkpoint = checkpoints[0]
                digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                assert digest == report["hashes"][str(checkpoint)]
                eligible.append(
                    {
                        "arm": arm,
                        "step": step,
                        "checkpoint": str(checkpoint),
                        "checkpoint_sha256": digest,
                        "screen_report": str(report_path),
                        "screen_sha256": hashlib.sha256(
                            report_path.read_bytes()
                        ).hexdigest(),
                        "score": [
                            report[k]
                            for k in ("completed", "mean_gates", "mean_reward")
                        ],
                    }
                )
            if eligible:
                # Stable max retains the earlier scheduled checkpoint on an exact tie.
                selected.append(max(eligible, key=lambda row: tuple(row["score"])))
    return {
        "selected_utc": utc_now(),
        "rule": "Per-arm maximum of completions, mean gates, mean episodic reward on the declared common screen; exact ties retain earlier checkpoint.",
        "selected": selected,
        "missing_screens": missing,
        "scope": "Ideal-estimator simulation evaluation; no physical flight qualification.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocator-comparison", type=Path, required=True)
    parser.add_argument("--horizon-comparison", type=Path, required=True)
    parser.add_argument("--evaluation-snapshot", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection-deadline", default="2026-09-20T15:30:00+00:00")
    parser.add_argument("--launch-deadline", default="2026-09-20T16:45:00+00:00")
    args = parser.parse_args()
    output, snapshot = args.output.resolve(), args.evaluation_snapshot.resolve()
    output.mkdir(parents=True, exist_ok=False)
    groups = [
        (
            args.allocator_comparison.resolve(),
            ["clip_control", "preserve_nominal", "preserve_dr"],
            [0, 32, 64, 96, 127],
        ),
        (
            args.horizon_comparison.resolve(),
            ["horizon_control", "horizon_long"],
            [0, 64, 127],
        ),
    ]
    selection_deadline = datetime.fromisoformat(args.selection_deadline)
    launch_deadline = datetime.fromisoformat(args.launch_deadline)
    assert selection_deadline.tzinfo is not None and launch_deadline.tzinfo is not None
    assert selection_deadline < launch_deadline
    scenarios = [
        ("seed22", ["--seed", "20260922"]),
        ("seed23", ["--seed", "20260923"]),
        ("handoff", ["--seed", "20260922", "--start", "handoff"]),
        ("randomized_plant", ["--seed", "20260922", "--randomized-plant"]),
        ("stress_timing", ["--seed", "20260922", "--timing-role", "validation_stress"]),
        ("reserved_timing", ["--seed", "20260922", "--timing-role", "reserved"]),
    ]
    write_json(
        output / "schedule.json",
        {
            "declared_utc": utc_now(),
            "selection_deadline": selection_deadline.isoformat(),
            "launch_deadline": launch_deadline.isoformat(),
            "groups": [
                {"root": str(root), "arms": arms, "steps": steps}
                for root, arms, steps in groups
            ],
            "scenarios": scenarios,
            "num_envs": 128,
            "maximum_concurrent_evaluations": 2,
            "evaluation_snapshot": str(snapshot),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    while datetime.now(timezone.utc) < selection_deadline:
        finished = True
        for root, _, _ in groups:
            complete, remaining = (
                root / "completed.json",
                root / "screens/remaining.json",
            )
            if not (complete.exists() and remaining.exists()):
                finished = False
                break
            reports = json.loads(complete.read_text())
            assert all(
                r["exit_code"] == 0
                and not r["changed_inputs"]
                and r["checkpoint_unchanged"]
                for r in reports
            )
            assert not json.loads(remaining.read_text()), (
                "screening ended with missing checkpoints"
            )
        if finished:
            break
        time.sleep(10)
    selection = select_actors(groups)
    write_json(output / "selection.json", selection)
    assert selection["selected"], "no successful scheduled screen is eligible"
    print(json.dumps(selection), flush=True)
    pending = [
        (actor, scenario, extra)
        for scenario, extra in scenarios
        for actor in selection["selected"]
    ]
    running: list[tuple[subprocess.Popen, Any, dict]] = []
    results = []
    last_launch = -1e9
    while pending or running:
        for process, log, row in running[:]:
            code = process.poll()
            if code is None:
                continue
            log.close()
            row.update(exit_code=code, finished_utc=utc_now())
            report_path = Path(row["output"]) / "report.json"
            if report_path.exists():
                report = json.loads(report_path.read_text())
                row.update(
                    {
                        k: report[k]
                        for k in [
                            "mean_gates",
                            "completed",
                            "mean_reward",
                            "max_export_error",
                            "changed_inputs",
                        ]
                    }
                )
                row["report_sha256"] = hashlib.sha256(
                    report_path.read_bytes()
                ).hexdigest()
            results.append(row)
            write_json(output / "progress.json", results)
            print(json.dumps(row), flush=True)
            running.remove((process, log, row))
        if pending and datetime.now(timezone.utc) >= launch_deadline:
            write_json(output / "not_started.json", pending)
            pending = []
        if pending and len(running) < 2 and time.monotonic() - last_launch >= 40:
            memory = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            # Stagger startup so the previous Kit process has allocated its GPU buffers.
            if int(memory.splitlines()[0]) >= 5000:
                actor, scenario, extra = pending.pop(0)
                name = f"{actor['arm']}_{scenario}"
                directory = output / name
                checkpoint = Path(actor["checkpoint"])
                assert (
                    hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                    == actor["checkpoint_sha256"]
                )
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
                    *extra,
                ]
                row = {
                    "arm": actor["arm"],
                    "step": actor["step"],
                    "scenario": scenario,
                    "started_utc": utc_now(),
                    "output": str(directory),
                }
                write_json(
                    output / f"{name}_command.json",
                    {
                        **row,
                        "command": command,
                        "cwd": str(snapshot),
                        "gpu_free_mib_before_launch": memory,
                        "checkpoint_sha256": actor["checkpoint_sha256"],
                    },
                )
                log = (output / f"{name}.log").open("w")
                process = subprocess.Popen(
                    command,
                    cwd=snapshot,
                    env={
                        **os.environ,
                        "OMNI_KIT_ACCEPT_EULA": "YES",
                        "PYTHONPATH": str(snapshot),
                    },
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                running.append((process, log, row))
                last_launch = time.monotonic()
        if pending or running:
            time.sleep(5)
    write_json(output / "completed.json", results)
    assert all(
        r["exit_code"] == 0 and not r.get("changed_inputs", ["missing"])
        for r in results
    )


if __name__ == "__main__":
    main()
