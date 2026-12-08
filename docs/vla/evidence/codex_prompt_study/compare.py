"""Compare two completed studies on identical starts, prompts and recorded frames."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from drone_vla.waypoint_policy import SINGLE_FRAME_PROMPTS


def keyed(path: Path, fields: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, str]]:
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(row[f] for f in fields): row for row in rows}
    assert len(result) == len(rows), path
    return result


def compare(first: Path, second: Path) -> dict:
    flights = [
        keyed(d / "flights.csv", ("split", "style", "task", "episode", "seed"))
        for d in (first, second)
    ]
    a, b = flights
    assert len(a) == 18 and a.keys() == b.keys()
    outcomes: dict[str, dict[str, int]] = defaultdict(
        lambda: {"both_pass": 0, "first_only": 0, "second_only": 0, "both_miss": 0}
    )
    for key in a:
        split, style = key[:2]
        split = "gate-history" if style == "gate-history" else split
        label = {
            (True, True): "both_pass",
            (True, False): "first_only",
            (False, True): "second_only",
            (False, False): "both_miss",
        }[a[key]["success"] == "True", b[key]["success"] == "True"]
        outcomes[f"{split}/{style}"][label] += 1

    frames = [
        keyed(d / "frame-errors.csv", ("style", "index", "task", "episode", "tick"))
        for d in (first, second)
    ]
    a, b = frames
    assert len(a) == 120 and a.keys() == b.keys()
    paired_frames = {}
    for style in SINGLE_FRAME_PROMPTS:
        keys = [k for k in a if k[0] == style]
        assert len(keys) == 40 and all(
            a[k]["expert_displacement_cm"] == b[k]["expert_displacement_cm"]
            for k in keys
        )
        # Positive difference means the second model had higher endpoint error.
        delta = np.round(
            [
                float(b[k]["position_error_cm"]) - float(a[k]["position_error_cm"])
                for k in keys
            ],
            3,
        )
        paired_frames[style] = {
            "second_minus_first_mean_error_cm": float(delta.mean()),
            "second_closer": int((delta < 0).sum()),
            "first_closer": int((delta > 0).sum()),
            "tied_at_csv_precision": int((delta == 0).sum()),
        }
    return {"paired_flights": outcomes, "paired_frame_errors": paired_frames}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second), indent=2))


if __name__ == "__main__":
    main()
