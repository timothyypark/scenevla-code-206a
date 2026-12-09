"""Fly held-out controller missions with their original language, camera pitch and start."""

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np

from drone_vla.synthetic_recording import digest, states
from drone_vla.trajectory import dump_json
from drone_vla.waypoint_execution import heading
from drone_vla.waypoint_policy import CODEX_PROMPTS

SEEDS = (43, 79)


def check_report(
    path: Path, backend: str, style: str, model: str, checkpoint: Path
) -> None:
    report = json.loads(path.read_text())
    assert report.get("backend") == backend, f"Expected a {backend} flight in {path}"
    if backend == "codex":
        assert report["model"] == model, f"Model mismatch in {path}"
        assert report.get("codex_prompt", "baseline") == style, (
            f"Prompt mismatch in {path}"
        )
    if backend == "openvla":
        assert Path(report["checkpoint"]).resolve() == checkpoint.resolve(), (
            f"Checkpoint mismatch in {path}"
        )
    assert report["reason"] in {"duration", "contact or clearance violation"}, (
        f"Flight interrupted by {report['reason']}. See {path}"
    )


def protocol(
    release: Path, campaign: Path, tasks: list[str], split: str = "test"
) -> list[dict]:
    manifest = json.loads((release / "release.json").read_text())
    root = campaign / manifest["source_campaign"]
    trials = []
    families = {e["task"] for e in manifest["episodes"] if e["split"] == split}
    assert not (set(tasks) - families), f"Unknown families: {set(tasks) - families}"
    assert len(set(tasks)) == len(tasks), "Duplicate task selection"
    for task in tasks or sorted(families):
        heldout = sorted(
            (
                e
                for e in manifest["episodes"]
                if e["split"] == split and e["task"] == task
            ),
            key=lambda e: e["id"],
        )
        seeds = SEEDS if split == "test" else SEEDS[:1]
        for entry, seed in zip(heldout, seeds):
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
    parser.add_argument("--backend", choices=("openvla", "codex"), default="openvla")
    parser.add_argument(
        "--model", default="gpt-6.2-sol", help="Codex model for this benchmark"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=os.environ.get(
            "OPENVLA_CHECKPOINT", "outputs/models/vla_12_5/checkpoints/step-011926.pt"
        ),
    )
    parser.add_argument("--codex-prompt", choices=CODEX_PROMPTS, default="baseline")
    parser.add_argument(
        "--shard",
        type=int,
        nargs=2,
        default=(0, 1),
        metavar=("INDEX", "COUNT"),
        help="Run every COUNT-th trial starting at zero-based INDEX on its own SITL ports",
    )
    parser.add_argument(
        "--release",
        type=Path,
        default=Path("outputs/datasets/controller_scene_waypoints_1000_v1"),
    )
    parser.add_argument("--campaign", type=Path, default=Path("outputs/synthetic"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument(
        "--gpu-lock", type=Path, help="Serialize each flight with other simulator jobs"
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=[],
        help="Evaluate a subset of the release task families",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--port-base",
        type=int,
        default=5090,
        help="First SITL port offset for this benchmark",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trials = protocol(args.release, args.campaign, args.tasks, args.split)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        assert trials == json.loads(protocol_path.read_text())
    else:
        dump_json(protocol_path, trials)
    if args.prepare_only:
        return
    index, count = args.shard
    assert 0 <= index < count
    for trial in trials[index::count]:
        folder = args.output / trial["episode"]
        report_path = folder / "report.json"
        if report_path.exists():
            check_report(
                report_path,
                args.backend,
                args.codex_prompt,
                args.model,
                args.checkpoint,
            )
            continue
        command = [
            "scripts/run_vla_inference.sh",
            "isaac",
            "--backend",
            args.backend,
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
            str(args.port_base + 20 * index),
        ]
        if args.backend == "codex":
            command.extend(["--model", args.model, "--codex-prompt", args.codex_prompt])
        if args.backend == "openvla":
            command.extend(["--checkpoint", str(args.checkpoint)])
        if args.gpu_lock:
            command = ["flock", str(args.gpu_lock), *command]
        log_path = folder.with_suffix(".log")
        with log_path.open("a") as log:
            result = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        print(trial["task"], trial["seed"], result.returncode, flush=True)
        assert report_path.is_file(), (
            f"Flight produced no report (exit {result.returncode}). See {log_path}"
        )
        check_report(
            report_path, args.backend, args.codex_prompt, args.model, args.checkpoint
        )


if __name__ == "__main__":
    main()
