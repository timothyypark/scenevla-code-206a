"""Replay identical archived exposures; the expert waypoint is read only for scoring."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from drone_vla.waypoint_policy import (
    SINGLE_FRAME_PROMPTS,
    atomic_json,
    codex_prediction,
    scene_map,
)


def select(samples: list[dict], live_ids: set[str]) -> list[int]:
    families = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(samples):
        if row["episode"] not in live_ids:
            families[row["task"]][row["episode"]].append(i)
    indices = []
    for episodes in families.values():
        frames = sorted(episodes[min(episodes)], key=lambda i: samples[i]["tick"])
        indices.extend([frames[0], frames[-1]])
    assert len(set(indices)) == len(indices) == 40
    return sorted(indices)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("styles", nargs="+", choices=SINGLE_FRAME_PROMPTS)
    p.add_argument("--model", default="gpt-6.2-sol")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base = Path("outputs/waypoint_validation")
    offline = base / "controller-codex-400"
    data = json.loads((offline / "offline.json").read_text())
    assert data["model"] == "gpt-6.2-sol"
    protocols = json.loads((base / "controller-all-codex/protocol.json").read_text())
    indices = select(data["samples"], {r["episode"] for r in protocols})
    graph = scene_map(Path("outputs/datasets/controller_scene_waypoints_1000_v1"))

    def predict(item: tuple[int, str]) -> None:
        i, style = item
        dest = args.output / f"{i:06}-{style}.json"
        if dest.is_file():
            prior = json.loads(dest.read_text())
            assert prior.get("model", "gpt-6.2-sol") == args.model, dest
            return
        row = data["samples"][i]
        prefix = offline / "requests" / f"{i:06}"
        req = json.loads(prefix.with_suffix(".request.json").read_text())
        assert (
            req["episode"] == row["episode"]
            and abs(req["stamp"] * 480 - row["tick"]) < 0.01
        )
        pred = codex_prediction(
            req, prefix.with_suffix(".png"), graph, args.model, 60, style
        )
        assert pred.shape == (3, 4) and np.isfinite(pred).all()
        atomic_json(
            dest,
            {
                "model": args.model,
                "index": i,
                "style": style,
                "task": row["task"],
                "episode": req["episode"],
                "tick": row["tick"],
                "prediction": pred.tolist(),
            },
        )

    # Alternate treatment order to distribute provider load and time across arms.
    items = [
        (i, s)
        for j, i in enumerate(indices)
        for s in (args.styles if j % 2 == 0 else reversed(args.styles))
    ]
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(predict, items))


if __name__ == "__main__":
    main()
