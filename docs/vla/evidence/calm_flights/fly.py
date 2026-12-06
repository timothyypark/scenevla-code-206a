"""Run the four calm-air tasks sequentially on one GPU, retaining failed flights."""

import argparse
import json
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("backend", choices=("codex", "openvla"))
args = parser.parse_args()
args.root.mkdir(exist_ok=True, parents=True)
tasks = json.loads(Path(__file__).with_name("tasks.json").read_text())
for name, task in tasks.items():
    folder = args.root / f"{args.backend}-{name}"
    command = [
        "scripts/run_vla_inference.sh",
        "isaac",
        "--backend",
        args.backend,
        "--mode",
        "pause",
        "--seed",
        "43",
        "--timeout",
        "60",
        "--port-offset",
        "4960" if args.backend == "codex" else "4990",
        "--start",
        *map(str, task["start"]),
        "--duration",
        str(task["duration"]),
        "--instruction",
        task["instruction"],
        "--output",
        str(folder),
    ]
    if args.backend == "codex":
        command.extend(["--model", "gpt-6.2-sol"])
    with folder.with_suffix(".log").open("x") as log:
        result = subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    print(folder.name, result.returncode, flush=True)
