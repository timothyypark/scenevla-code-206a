#!/usr/bin/env python3
"""Rescale a clipped-policy output head for the smooth human envelope."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--head-scale", type=float, default=0.05)
    parser.add_argument("--collective-bias-offset", type=float, default=-0.09)
    parser.add_argument("--noise-std", type=float, default=0.05)
    args = parser.parse_args()
    assert 0.0 < args.head_scale <= 1.0
    assert 0.0 < args.noise_std <= 1.0

    checkpoint = torch.load(args.source, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    assert isinstance(state, dict)
    state["actor.8.weight"] *= args.head_scale
    state["actor.8.bias"] *= args.head_scale
    state["actor.8.bias"][3] += args.collective_bias_offset
    state["log_std"] = torch.full_like(state["log_std"], args.noise_std).log()
    checkpoint["human_envelope_seed"] = {
        "source": str(args.source),
        "head_scale": args.head_scale,
        "collective_bias_offset": args.collective_bias_offset,
        "noise_std": args.noise_std,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
