# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Run the declared gamma comparison after the frozen allocator comparison."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from drone_racer.validation.run_physical_comparison import hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix-comparison", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output, snapshot = args.output.resolve(), args.snapshot.resolve()
    output.mkdir(parents=True, exist_ok=False)
    prefix = args.prefix_comparison.resolve()
    start_deadline = datetime(2026, 9, 20, 14, 30, tzinfo=timezone.utc)
    schedule = {
        "declared_utc": "2026-09-20T12:48:00+00:00",
        "waiting_since_utc": datetime.now(timezone.utc).isoformat(),
        "latest_start_utc": start_deadline.isoformat(),
        "source_hashes": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                Path(__file__).resolve().parents[2] / "drone_racer/validation/run_physical_comparison.py",
            ]
        },
    }
    (output / "schedule.json").write_text(json.dumps(schedule, indent=2) + "\n")
    while datetime.now(timezone.utc) < start_deadline:
        completion = prefix / "completed.json"
        if completion.exists():
            reports = json.loads(completion.read_text())
            assert len(reports) == 3
            assert all(
                r["exit_code"] == 0
                and not r["changed_inputs"]
                and r["checkpoint_unchanged"]
                for r in reports
            )
            memory = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            if int(memory.splitlines()[0]) >= 8000:
                (output / "gpu_memory_before_launch.txt").write_text(memory)
                break
        time.sleep(10)
    else:
        (output / "not_started.json").write_text(
            json.dumps(
                {
                    "reason": "declared latest start reached before prerequisites and GPU capacity were available"
                },
                indent=2,
            )
            + "\n"
        )
        return
    checkpoints = list((prefix / "checkpoints/preserve_nominal").glob("*/model_127.pt"))
    assert len(checkpoints) == 1
    checkpoint = checkpoints[0]
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    def run(arm: tuple[str, float]) -> dict[str, object]:
        name, gamma = arm
        before = hashes(snapshot)
        command = [
            "uv",
            "run",
            "--no-project",
            "--python",
            str(args.python),
            "python",
            "-u",
            "drone_racer/training/rsl_rl/train.py",
            "--task",
            "Isaac-Archer-B2-Physical-Train-v1",
            "--headless",
            "--num_envs",
            "1024",
            "--seed",
            "20260929",
            "--max_iterations",
            "128",
            "--checkpoint",
            str(checkpoint),
            "--weights-only",
            "--run_name",
            name,
            "agent.save_interval=32",
            f"agent.algorithm.gamma={gamma}",
            f"agent.experiment_name={output / 'checkpoints' / name}",
        ]
        manifest = {
            "arm": name,
            "gamma": gamma,
            "command": command,
            "cwd": str(snapshot),
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint_sha256": checkpoint_hash,
            "hashes": before,
        }
        (output / f"{name}_inputs.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        with (output / f"{name}.log").open("w") as log:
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
        report = {
            "arm": name,
            "gamma": gamma,
            "exit_code": result.returncode,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "changed_inputs": [
                p
                for p, digest in before.items()
                if hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest
            ],
            "checkpoint_unchanged": hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            == checkpoint_hash,
        }
        (output / f"{name}_completed.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps(report), flush=True)
        return report

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(run, [("horizon_control", 0.990025), ("horizon_long", 0.9975)])
        )
    (output / "completed.json").write_text(json.dumps(results, indent=2) + "\n")
    assert all(
        r["exit_code"] == 0 and not r["changed_inputs"] and r["checkpoint_unchanged"]
        for r in results
    )


if __name__ == "__main__":
    main()
