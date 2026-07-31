#!/usr/bin/env python3
"""Warm-start the deployable v13 policy from a trained v12 flight controller."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def copy_columns(
    target: torch.Tensor,
    source: torch.Tensor,
    index_pairs: tuple[tuple[slice, slice], ...],
) -> torch.Tensor:
    result = torch.zeros_like(target)
    for source_index, target_index in index_pairs:
        result[:, target_index] = source[:, source_index]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v12", type=Path, required=True)
    parser.add_argument("--v13-template", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    v12 = torch.load(args.v12, map_location="cpu", weights_only=False)
    v13 = torch.load(args.v13_template, map_location="cpu", weights_only=False)
    source = v12["model_state_dict"]
    target = v13["model_state_dict"]

    actor_pairs = ((slice(0, 9), slice(0, 9)), (slice(9, 21), slice(13, 25)))
    critic_pairs = (
        *actor_pairs,
        (slice(33, 56), slice(39, 62)),
    )
    target["actor.0.weight"] = copy_columns(
        target["actor.0.weight"], source["actor.0.weight"], actor_pairs
    )
    target["critic.0.weight"] = copy_columns(
        target["critic.0.weight"], source["critic.0.weight"], critic_pairs
    )
    for network in ("actor", "critic"):
        for layer in (0, 2, 4, 6):
            bias = f"{network}.{layer}.bias"
            target[bias] = source[bias].clone()
            if layer:
                weight = f"{network}.{layer}.weight"
                target[weight] = source[weight].clone()

    for normalizer, pairs in (
        ("actor_obs_normalizer", actor_pairs),
        ("critic_obs_normalizer", critic_pairs),
    ):
        for statistic, default in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
            key = f"{normalizer}.{statistic}"
            value = torch.full_like(target[key], default)
            for source_index, target_index in pairs:
                value[:, target_index] = source[key][:, source_index]
            target[key] = value
        target[f"{normalizer}.count"] = source[f"{normalizer}.count"].clone()

    target["log_std"] = torch.full_like(target["log_std"], torch.tensor(1e-4).log())
    v13["model_state_dict"] = target
    v13["optimizer_state_dict"]["state"] = {}
    v13["iter"] = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(v13, args.out)

    print(f"v12: {args.v12}")
    print(f"v13 template: {args.v13_template}")
    print(f"wrote: {args.out}")


if __name__ == "__main__":
    main()
