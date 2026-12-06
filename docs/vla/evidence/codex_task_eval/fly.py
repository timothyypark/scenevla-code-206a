"""Run the fixed Codex flight tasks, retaining every trial and exit status."""

import argparse
import json
import signal
import subprocess
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory for trial outputs")
    parser.add_argument("--tasks", nargs="+", help="Run only these protocol tasks")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    for seed in protocol["seeds"]:
        for name in args.tasks or protocol["tasks"]:
            task = protocol["tasks"][name]
            label = f"{name}-{seed}"
            start = protocol["start"].copy()
            start[3] = task.get("start_yaw_rad", start[3])
            cmd = [
                "scripts/run_vla_inference.sh",
                "isaac",
                "--backend",
                "codex",
                "--model",
                protocol["model"],
                "--mode",
                "pause",
                "--wind",
                "0.075",
                "--hover-drift",
                "0",
                "--waypoint-time-scale",
                "1",
                "--port-offset",
                "4820",
                "--seed",
                str(seed),
                "--start",
                *map(str, start),
                "--timeout",
                str(protocol["timeout_wall_s"]),
                "--duration",
                str(task["duration_s"]),
                "--instruction",
                task["instruction"],
                "--output",
                str(args.root / label),
            ]
            print(f"{label} started", flush=True)
            begin = time.monotonic()
            with (args.root / f"{label}.log").open("x") as log:
                process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                expired = False
                try:
                    process.wait(
                        task.get(
                            "episode_wall_limit_s", protocol["episode_wall_limit_s"]
                        )
                    )
                except subprocess.TimeoutExpired:
                    expired = True
                    process.send_signal(signal.SIGINT)
                    process.wait(45)
            status = {
                "returncode": process.returncode,
                "wall_limit_reached": expired,
                "elapsed_s": time.monotonic() - begin,
            }
            (args.root / f"{label}.run.json").write_text(json.dumps(status))
            print(label, status, flush=True)


if __name__ == "__main__":
    main()
