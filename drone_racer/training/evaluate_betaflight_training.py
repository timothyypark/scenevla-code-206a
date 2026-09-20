"""Prospective paired evaluation of fixed-budget actual Betaflight learning.

Wait for a declared checkpoint number, freeze all actors, then use untouched
reset seeds. Preserve transport failures and unstarted cases without retries.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ready(run: Path, checkpoint: int) -> bool:
    progress = run / "progress.json"
    if not progress.exists():
        return False
    try:
        rows = json.loads(progress.read_text())
    except json.JSONDecodeError:
        return False  # producer may be in the middle of publishing progress
    return any(row["update"] == checkpoint and "actor_sha256" in row for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in [
        "nominal-run",
        "randomized-run",
        "snapshot",
        "firmware",
        "eeprom",
        "flightstack-sitl",
        "numeric",
        "output",
    ]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261050)
    parser.add_argument("--workers", type=int, choices=[1, 2], default=2)
    parser.add_argument("--launch-deadline", default="2026-09-20T16:45:00+00:00")
    args = parser.parse_args()
    output, snapshot = args.output.resolve(), args.snapshot.resolve()
    output.mkdir(parents=True, exist_ok=False)
    deadline = datetime.fromisoformat(args.launch_deadline)
    assert deadline.tzinfo is not None
    runs = {
        "nominal": args.nominal_run.resolve(),
        "randomized": args.randomized_run.resolve(),
    }
    scenarios = [
        (f"handoff_{index}", args.seed + index, ["--start", "handoff", "--jitter"])
        for index in range(4)
    ]
    scenarios += [
        ("upper", args.seed + 4, ["--start", "approach", "--gate", "8", "--jitter"]),
        ("lower", args.seed + 5, ["--start", "approach", "--gate", "9", "--jitter"]),
        (
            "physical_uncertainty",
            args.seed + 6,
            ["--start", "handoff", "--jitter", "--domain-randomization"],
        ),
        (
            "sensor_stress",
            args.seed + 7,
            ["--start", "handoff", "--jitter", "--timing-role", "validation_stress"],
        ),
        (
            "sensor_reserved",
            args.seed + 8,
            ["--start", "handoff", "--jitter", "--timing-role", "reserved"],
        ),
    ]
    workers = ((5000, (1, 3, 17, 19)), (5200, (9, 11, 13, 23)))[: args.workers]
    schedule = {
        "declared_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": args.checkpoint,
        "selection": "Fixed update budget chosen before results; no best-checkpoint search.",
        "runs": {key: str(value) for key, value in runs.items()},
        "snapshot": str(snapshot),
        "scenarios": scenarios,
        "duration_limit_s": 120,
        "launch_deadline": args.launch_deadline,
        "runner_sha256": digest(Path(__file__)),
        "workers": [{"port_offset": port, "cpus": cpus} for port, cpus in workers],
        "limits": "Small paired diagnostics conditional on these two training seeds/runs and ideal estimation; no zero-shot physical qualification. Failure reports remain visible and are not retried.",
    }
    (output / "schedule.json").write_text(json.dumps(schedule, indent=2) + "\n")
    while not all(ready(run, args.checkpoint) for run in runs.values()):
        if datetime.now(timezone.utc) >= deadline:
            (output / "not_started.json").write_text(
                json.dumps(
                    {
                        "reason": "Declared checkpoints unavailable before launch deadline."
                    }
                )
                + "\n"
            )
            return
        time.sleep(10)
    warm_starts = [
        json.loads((run / "manifest.json").read_text())["warm_start_sha256"]
        for run in runs.values()
    ]
    assert len(set(warm_starts)) == 1
    selected = {
        "warm_start": runs["nominal"] / "actor_000.pt",
        **{name: run / f"actor_{args.checkpoint:03d}.pt" for name, run in runs.items()},
    }
    actors = {}
    for name, source in selected.items():
        if name != "warm_start":
            rows = json.loads((runs[name] / "progress.json").read_text())
            expected = next(
                row["actor_sha256"] for row in rows if row["update"] == args.checkpoint
            )
            assert digest(source) == expected
        copied = output / f"{name}.pt"
        shutil.copy2(source, copied)
        actors[name] = {
            "path": str(copied),
            "sha256": digest(copied),
            "source": str(source),
        }
    (output / "selection.json").write_text(json.dumps(actors, indent=2) + "\n")
    jobs = [
        (name, scenario, seed, flags)
        for scenario, seed, flags in scenarios
        for name in actors
    ]
    environment = {
        **os.environ,
        "PYTHONPATH": f"{snapshot}:{args.numeric.resolve()}:{args.flightstack_sitl.resolve()}",
    }
    results = []
    lock = threading.Lock()

    def worker(index: int) -> None:
        port, cpus = workers[index]
        for name, scenario, seed, flags in jobs[index :: len(workers)]:
            if datetime.now(timezone.utc) >= deadline:
                break
            actor = actors[name]
            assert digest(Path(actor["path"])) == actor["sha256"]
            stem = f"{scenario}_{name}"
            destination = output / stem
            command = [
                "taskset",
                "-c",
                ",".join(map(str, cpus)),
                "uv",
                "run",
                "--no-project",
                "--python",
                sys.executable,
                "python",
                "-u",
                str(snapshot / "drone_racer/interfaces/evaluate_sitl_policy.py"),
                "--actor",
                actor["path"],
                "--model",
                str(
                    snapshot / "docs/validation_20260920/motor_response_candidate.json"
                ),
                "--source",
                str(args.firmware.resolve()),
                "--eeprom",
                str(args.eeprom.resolve()),
                "--flightstack-sitl",
                str(args.flightstack_sitl.resolve()),
                "--output",
                str(destination),
                "--duration",
                "120",
                "--seed",
                str(seed),
                "--port-offset",
                str(port),
                *flags,
            ]
            (output / f"{stem}_command.json").write_text(
                json.dumps(
                    {
                        "command": command,
                        "cwd": str(snapshot),
                        "actor_sha256": actor["sha256"],
                    },
                    indent=2,
                )
                + "\n"
            )
            with (output / f"{stem}.log").open("w") as log:
                process = subprocess.run(
                    command,
                    cwd=snapshot,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            row = {
                "arm": name,
                "scenario": scenario,
                "seed": seed,
                "exit_code": process.returncode,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
            }
            report_path = destination / "report.json"
            if report_path.exists():
                report = json.loads(report_path.read_text())
                row.update(
                    {
                        key: report[key]
                        for key in [
                            "transport_completed",
                            "gates",
                            "course_completed",
                            "full_start_completed",
                            "policy_termination",
                            "simulated_s",
                            "failure",
                            "changed_inputs",
                        ]
                    }
                )
                row["report_sha256"] = digest(report_path)
            with lock:
                results.append(row)
                (output / "progress.json").write_text(
                    json.dumps(results, indent=2) + "\n"
                )
                print(json.dumps(row), flush=True)

    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        list(pool.map(worker, range(len(workers))))
    done = {(row["arm"], row["scenario"]) for row in results}
    (output / "not_started.json").write_text(
        json.dumps([job[:3] for job in jobs if job[:2] not in done], indent=2) + "\n"
    )
    (output / "completed.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
