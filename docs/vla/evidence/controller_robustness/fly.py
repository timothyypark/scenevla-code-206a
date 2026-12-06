"""Fly held-out controller missions with their original language, camera pitch and start."""

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from drone_vla.synthetic_recording import digest, states
from drone_vla.trajectory import dump_json
from drone_vla.waypoint_execution import heading

SEEDS = (43, 79)


def protocol(release: Path, campaign: Path, tasks: list[str]) -> list[dict]:
    manifest = json.loads((release / "release.json").read_text())
    root = campaign / manifest["source_campaign"]
    trials = []
    families = {e["task"] for e in manifest["episodes"] if e["split"] == "test"}
    assert not (set(tasks) - families), f"Unknown families: {set(tasks) - families}"
    assert len(set(tasks)) == len(tasks), "Duplicate task selection"
    for task in tasks or sorted(families):
        heldout = sorted(
            (
                e
                for e in manifest["episodes"]
                if e["split"] == "test" and e["task"] == task
            ),
            key=lambda e: e["id"],
        )
        for entry, seed in zip(heldout[: len(SEEDS)], SEEDS, strict=True):
            folder = root / entry["source"]
            assert digest(folder / "physx/manifest.json") == entry["id"]
            labels = map(
                json.loads,
                (folder.parent / "language/episodes.jsonl").read_text().splitlines(),
            )
            label = next(row for row in labels if row["episode_id"] == entry["id"])
            meta = json.loads((folder / "mission.json").read_text())
            state = states(folder / "physx")
            assert state["tick"][0] == 0
            trials.append(
                {
                    "task": task,
                    "episode": entry["id"],
                    "source": str(folder),
                    "seed": seed,
                    "instruction": label["language"]["instruction"],
                    "start": [
                        *state["position"][0].tolist(),
                        heading(state["orientation_wxyz"][0]),
                    ],
                    "pitch": meta["mission"]["camera"]["pitch_deg"],
                    # Pause-mode takes 3 s to fly 1.5 s of predictions, plus at least
                    # 0.2 s for each handoff. Allow startup and a terminal dwell.
                    "budget_s": math.ceil(meta["duration_s"] * 3.2 / 1.5 + 4),
                }
            )
    return trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--release",
        type=Path,
        default=Path("outputs/datasets/controller_scene_waypoints_1000_v1"),
    )
    parser.add_argument("--campaign", type=Path, default=Path("outputs/synthetic"))
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=[],
        help="Evaluate a subset of the release task families",
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trials = protocol(args.release, args.campaign, args.tasks)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        assert trials == json.loads(protocol_path.read_text())
    else:
        dump_json(protocol_path, trials)
    if args.prepare_only:
        return
    for trial in trials:
        folder = args.output / trial["episode"]
        if (folder / "report.json").exists():
            continue
        command = [
            "scripts/run_vla_inference.sh",
            "isaac",
            "--backend",
            "openvla",
            "--mode",
            "pause",
            "--seed",
            str(trial["seed"]),
            "--duration",
            str(trial["budget_s"]),
            "--start",
            # argparse treats negative scientific notation as an option name.
            *(np.format_float_positional(value) for value in trial["start"]),
            "--camera-pitch",
            str(trial["pitch"]),
            "--instruction",
            trial["instruction"],
            "--timeout",
            "60",
            "--output",
            str(folder),
            "--release",
            str(args.release),
            "--port-offset",
            "5090",
        ]
        log_path = folder.with_suffix(".log")
        with log_path.open("a") as log:
            result = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        print(trial["task"], trial["seed"], result.returncode, flush=True)
        assert (folder / "report.json").is_file(), (
            f"Flight produced no report (exit {result.returncode}). See {log_path}"
        )


if __name__ == "__main__":
    main()
