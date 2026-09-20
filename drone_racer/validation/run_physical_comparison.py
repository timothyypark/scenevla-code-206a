# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Run the declared three-arm physical PPO comparison from frozen source trees."""

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path


def hashes(root: Path) -> dict[str, str]:
    files = [
        p
        for folder in (
            "drone_racer",
            "calibrations",
            "tracks",
            "docs/validation_20260920",
        )
        for p in (root / folder).rglob("*")
        if p.is_file()
        and p.suffix in {".py", ".yaml", ".json", ".txt", ".npz", ".usd", ".usda"}
    ]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-snapshot", type=Path, required=True)
    parser.add_argument("--preserve-snapshot", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.checkpoint.resolve()
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    def run(arm: tuple[str, Path, str]) -> dict[str, object]:
        name, snapshot, task = arm
        snapshot = snapshot.resolve()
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
            task,
            "--headless",
            "--num_envs",
            "1024",
            "--seed",
            "20260924",
            "--max_iterations",
            "128",
            "--checkpoint",
            str(checkpoint),
            "--weights-only",
            "--run_name",
            name,
            "agent.save_interval=16",
            f"agent.experiment_name={output / 'checkpoints' / name}",
        ]
        manifest = {
            "arm": name,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "cwd": str(snapshot),
            "command": command,
            "checkpoint": str(checkpoint),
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
        changed = [
            p
            for p, digest in before.items()
            if hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest
        ]
        report = {
            "arm": name,
            "exit_code": result.returncode,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "changed_inputs": changed,
            "checkpoint_unchanged": hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            == checkpoint_hash,
        }
        (output / f"{name}_completed.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps(report), flush=True)
        return report

    arms = [
        ("clip_control", args.clip_snapshot, "Isaac-Archer-B2-Physical-Train-v1"),
        (
            "preserve_nominal",
            args.preserve_snapshot,
            "Isaac-Archer-B2-Physical-Train-v1",
        ),
        ("preserve_dr", args.preserve_snapshot, "Isaac-Archer-B2-Physical-DR-v1"),
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run, arms))
    (output / "completed.json").write_text(json.dumps(results, indent=2) + "\n")
    assert all(
        r["exit_code"] == 0 and not r["changed_inputs"] and r["checkpoint_unchanged"]
        for r in results
    )


if __name__ == "__main__":
    main()
