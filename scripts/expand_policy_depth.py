#!/usr/bin/env python3
"""Insert two identity ReLU layers into a 4x512 actor and critic."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def expand_network(state: dict[str, torch.Tensor], name: str) -> None:
    output_weight = state.pop(f"{name}.8.weight")
    output_bias = state.pop(f"{name}.8.bias")
    reference = state[f"{name}.6.weight"]
    identity = torch.eye(512, dtype=reference.dtype, device=reference.device)
    zero = torch.zeros(512, dtype=reference.dtype, device=reference.device)
    for layer in (8, 10):
        state[f"{name}.{layer}.weight"] = identity.clone()
        state[f"{name}.{layer}.bias"] = zero.clone()
    state[f"{name}.12.weight"] = output_weight
    state[f"{name}.12.bias"] = output_bias


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    checkpoint = torch.load(args.source, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    assert isinstance(state, dict)
    expand_network(state, "actor")
    expand_network(state, "critic")
    checkpoint.pop("optimizer_state_dict", None)
    checkpoint["iter"] = 0
    checkpoint["depth_expansion"] = {
        "source": str(args.source),
        "hidden_dims": [512, 512, 512, 512, 512, 512],
        "method": "two identity ReLU layers before output",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
