"""Compare model predictions on identical camera exposures from held-out flights."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from drone_vla.flight_media import recorded_images
from drone_vla.policy_worker import PolicyWorker
from drone_vla.synthetic_recording import digest, states
from drone_vla.trajectory import dump_json
from drone_vla.waypoint_execution import HORIZONS, Snapshot
from drone_vla.waypoint_labels import measured_actions
from drone_vla.waypoint_policy import policy_arguments, policy_model


def evaluate(args: argparse.Namespace, worker: PolicyWorker | None) -> dict:
    manifest = json.loads((args.release / "release.json").read_text())
    campaign = args.campaign / manifest["source_campaign"]
    test = [e for e in manifest["episodes"] if e["split"] == "test"]
    rng = np.random.default_rng(args.seed)
    if args.one_per_task:
        families = sorted({entry["task"] for entry in test})
        selected = []
        for family in families:
            candidates = [entry for entry in test if entry["task"] == family]
            selected.append(candidates[rng.integers(len(candidates))])
    else:
        selected = [test[i] for i in rng.choice(len(test), args.count, replace=False)]
    samples = []
    for index, entry in enumerate(selected):
        folder = campaign / entry["source"]
        physx = folder / "physx"
        assert digest(physx / "manifest.json") == entry["id"]
        assert digest(physx / "integrity.json") == entry["integrity_sha256"]
        labels = map(
            json.loads,
            (folder.parent / "language/episodes.jsonl").read_text().splitlines(),
        )
        label = next(row for row in labels if row["episode_id"] == entry["id"])
        inventory = json.loads((physx / "integrity.json").read_text())
        assert (
            digest(physx / "state/index.json")
            == inventory["state/index.json"]["sha256"]
        )
        assert digest(physx / "frames.jsonl") == inventory["frames.jsonl"]["sha256"]
        state = states(physx)
        rows = list(map(json.loads, (physx / "frames.jsonl").read_text().splitlines()))
        candidates = [
            row
            for row in rows
            if row["tick"] % 160 == 0 and row["tick"] + 720 <= state["tick"][-1]
        ]
        row = candidates[rng.integers(len(candidates))]
        bgr = next(
            p
            for i, p in enumerate(recorded_images(physx, rows))
            if i == row["frame_id"]
        )
        tick = row["tick"]
        i = np.searchsorted(state["tick"], tick)
        assert state["tick"][i] == tick
        pose = np.r_[state["position"][i], state["orientation_wxyz"][i]]
        expected = np.vstack(
            [
                measured_actions(state, np.array([tick]), round(h * 480))
                for h in HORIZONS
            ]
        )
        snap = Snapshot(entry["id"], index, row["t_sim"], pose)
        sample = {
            "episode": snap.episode,
            "task": entry["task"],
            "instruction": label["language"]["instruction"],
            "tick": tick,
            "expected": expected.tolist(),
        }
        prediction = np.zeros((3, 4))
        if worker:
            worker.submit(
                snap,
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                label["language"]["instruction"],
                0.0,
            )
            deadline = time.monotonic() + args.timeout
            reply = worker.poll(index)
            while reply is None and time.monotonic() < deadline:
                time.sleep(0.01)
                reply = worker.poll(index)
            if reply is None or "error" in reply:
                samples.append(
                    {
                        **sample,
                        "error": reply["error"] if reply else "Inference timeout",
                    }
                )
                continue
            assert (reply["episode"], reply["index"]) == (snap.episode, index)
            prediction = np.array(reply["rows"])
        delta = prediction - expected
        samples.append(
            {
                **sample,
                "prediction": prediction.tolist(),
                "position_error_m": np.linalg.norm(delta[:, :3], axis=1).tolist(),
                "yaw_error_rad": np.abs(np.angle(np.exp(1j * delta[:, 3]))).tolist(),
            }
        )
    errors = [row for row in samples if "prediction" in row]
    return {
        "split": "test",
        "seed": args.seed,
        "backend": args.backend if worker else "stationary baseline",
        "model": policy_model(args) or None,
        "horizons_s": HORIZONS.tolist(),
        "returned": len(errors),
        "attempted": len(samples),
        "mean_position_error_m": np.mean(
            [r["position_error_m"] for r in errors], axis=0
        ).tolist()
        if errors
        else None,
        "mean_absolute_yaw_error_rad": np.mean(
            [r["yaw_error_rad"] for r in errors], axis=0
        ).tolist()
        if errors
        else None,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    policy_arguments(parser, baseline="hold")
    parser.add_argument("--campaign", type=Path, default=Path("outputs/synthetic"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=31)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--count", type=int, default=4)
    selection.add_argument(
        "--one-per-task",
        action="store_true",
        help="Sample a held-out flight from every task family",
    )
    args = parser.parse_args()
    assert args.count > 0
    args.output.mkdir(parents=True, exist_ok=False)
    if args.backend == "hold":
        report = evaluate(args, None)
    else:
        with PolicyWorker.start(args, args.output / "requests") as worker:
            report = evaluate(args, worker)
    dump_json(args.output / "offline.json", report)
    print(report["backend"], report["mean_position_error_m"])
    if report["returned"] < report["attempted"]:
        raise SystemExit(
            f"Missing predictions: {report['attempted'] - report['returned']}; see offline.json"
        )


if __name__ == "__main__":
    main()
