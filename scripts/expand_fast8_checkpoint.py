#!/usr/bin/env python3
"""Insert identity ReLU layers into a converged 3x512 Fast8 checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def expand_network(state: dict[str, torch.Tensor], prefix: str) -> None:
    """Turn ``prefix`` 3x512 MLP into 4x512 without changing its function."""
    output_weight = state.pop(f"{prefix}.6.weight")
    output_bias = state.pop(f"{prefix}.6.bias")
    width = output_weight.shape[1]
    assert width == 512
    state[f"{prefix}.6.weight"] = torch.eye(width, dtype=output_weight.dtype)
    state[f"{prefix}.6.bias"] = torch.zeros(width, dtype=output_bias.dtype)
    state[f"{prefix}.8.weight"] = output_weight
    state[f"{prefix}.8.bias"] = output_bias


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--std", type=float, nargs=4, default=(0.12, 0.12, 0.08, 0.10))
    args = parser.parse_args()

    checkpoint = torch.load(args.source, map_location="cpu", weights_only=False)
    state: dict[str, torch.Tensor] = checkpoint["model_state_dict"]
    expand_network(state, "actor")
    expand_network(state, "critic")
    std = torch.tensor(args.std, dtype=state["log_std"].dtype)
    assert std.shape == state["log_std"].shape
    state["log_std"] = std.log()
    # Preserve the mature observation-normalizer count as well as its moments.
    # Resetting a 629M-sample count to 100k let the first 524k-step rollout
    # replace the input contract before PPO had made a meaningful update.
    for key in ("actor_obs_normalizer.count", "critic_obs_normalizer.count"):
        assert float(state[key]) > 1.0e8, (key, state[key])
    optimizer = checkpoint["optimizer_state_dict"]
    optimizer["state"] = {}
    parameter_count = 1 + sum(
        1 for key in state if key.startswith(("actor.", "critic."))
    )
    assert len(optimizer["param_groups"]) == 1
    optimizer["param_groups"][0]["params"] = list(range(parameter_count))
    checkpoint["iter"] = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.out)
    print(f"wrote function-preserving 4x512 checkpoint: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
