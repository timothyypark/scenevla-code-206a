#!/usr/bin/env python3
"""Merge compatible AIGP reset rails without losing per-sample gate labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SAMPLE_FIELDS = (
    "tau",
    "p_enu",
    "v_enu",
    "yaw",
    "quat_wxyz",
    "omega_flu",
    "next_gate",
)


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument(
        "--output",
        type=Path,
        default=repository / "drone_racer/tracks/q2_aigp_combined_transfer_rail.json",
    )
    args = parser.parse_args()
    assert len(args.inputs) >= 2 and all(path.is_file() for path in args.inputs)
    rails = [json.loads(path.read_text()) for path in args.inputs]
    for rail in rails:
        sample_count = len(rail["tau"])
        assert sample_count > 0
        assert all(len(rail[field]) == sample_count for field in SAMPLE_FIELDS)

    combined = {field: [] for field in SAMPLE_FIELDS}
    pad_idx: list[int] = []
    offset = 0
    for rail in rails:
        for field in SAMPLE_FIELDS:
            combined[field].extend(rail[field])
        pad_idx.extend(offset + int(index) for index in rail["pad_idx"])
        offset += len(rail["tau"])
    combined["pad_idx"] = pad_idx
    combined["meta"] = {
        "sources": [str(path.resolve()) for path in args.inputs],
        "frame": "Isaac environment-local ENU",
        "construction": "concatenated full-course flatness and live AIGP handoff rails",
        "sample_count": offset,
        "last_credited_gate": max(combined["next_gate"]),
        "crossings_tau": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(combined, indent=2) + "\n")
    print(
        f"saved {offset} states through gate {max(combined['next_gate'])} "
        f"to {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
