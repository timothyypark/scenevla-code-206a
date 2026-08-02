#!/usr/bin/env python3
"""Select gate-labelled samples from an AIGP reset rail."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from merge_aigp_rails import SAMPLE_FIELDS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gates", type=int, nargs="+", required=True)
    args = parser.parse_args()
    assert args.input.is_file() and len(set(args.gates)) == len(args.gates)

    rail: dict[str, object] = json.loads(args.input.read_text())
    next_gate = rail["next_gate"]
    assert isinstance(next_gate, list)
    selected = [index for index, gate in enumerate(next_gate) if gate in args.gates]
    assert selected

    output: dict[str, object] = {}
    for field in SAMPLE_FIELDS:
        values = rail[field]
        assert isinstance(values, list) and len(values) == len(next_gate)
        output[field] = [values[index] for index in selected]
    old_to_new = {old: new for new, old in enumerate(selected)}
    pad_idx = rail["pad_idx"]
    assert isinstance(pad_idx, list)
    output["pad_idx"] = [old_to_new[index] for index in pad_idx if index in old_to_new]
    output["meta"] = {
        "source": str(args.input.resolve()),
        "construction": "gate-filtered AIGP recovery rail",
        "selected_gates": args.gates,
        "sample_count": len(selected),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"saved {len(selected)} states for gates {args.gates} to {args.output}")


if __name__ == "__main__":
    main()
