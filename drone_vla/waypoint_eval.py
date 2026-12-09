"""Compare model predictions on identical camera exposures from held-out flights."""

import argparse
import json
import time
from collections.abc import Iterator
from itertools import islice, pairwise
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


def sampled_frames(
    physx: Path, rows: list[dict], last_tick: int, count: int, rng: np.random.Generator
) -> Iterator[tuple[dict, np.ndarray]]:
    """Decode once and sample one supervised exposure per equal-count time stratum."""
    eligible = [
        r["frame_id"]
        for r in rows
        if r["tick"] % 160 == 0 and r["tick"] + 720 <= last_tick
    ]
    assert len(eligible) >= count, (
        f"{physx} has only {len(eligible)} eligible exposures"
    )
    boundaries = np.linspace(0, len(eligible), count + 1, dtype=int)
    chosen = {eligible[rng.integers(lo, hi)] for lo, hi in pairwise(boundaries)}
    for row, bgr in islice(
        zip(rows, recorded_images(physx, rows), strict=True), max(chosen) + 1
    ):
        if row["frame_id"] in chosen:
            yield row, bgr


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
    for entry in selected:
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
        for row, bgr in sampled_frames(
            physx, rows, state["tick"][-1], args.frames_per_flight, rng
        ):
            index = len(samples)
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
                    "yaw_error_rad": np.abs(
                        np.angle(np.exp(1j * delta[:, 3]))
                    ).tolist(),
                }
            )
    errors = [row for row in samples if "prediction" in row]
    return {
        "split": "test",
        "seed": args.seed,
        "frames_per_flight": args.frames_per_flight,
        "backend": args.backend if worker else "stationary baseline",
        "model": policy_model(args) or None,
        **({"codex_prompt": args.codex_prompt} if args.backend == "codex" else {}),
        **({"checkpoint": str(args.checkpoint)} if args.backend == "openvla" else {}),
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
    parser.add_argument(
        "--frames-per-flight",
        type=int,
        default=1,
        help="Sample one exposure per equal-duration stratum of eligible ticks",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--count", type=int, default=4)
    selection.add_argument(
        "--one-per-task",
        action="store_true",
        help="Sample a held-out flight from every task family",
    )
    args = parser.parse_args()
    assert args.count > 0 and args.frames_per_flight > 0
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
