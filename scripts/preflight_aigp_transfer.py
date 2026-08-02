#!/usr/bin/env python3
"""Fail closed unless the Isaac-to-AIGP transfer assumptions are evidenced."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch


def actor_forward(state: dict[str, torch.Tensor], observations: torch.Tensor) -> torch.Tensor:
    layer_indices = sorted(
        int(key.split(".")[1])
        for key in state
        if key.startswith("actor.") and key.endswith(".weight")
    )
    activation = observations
    for position, layer_index in enumerate(layer_indices):
        activation = torch.nn.functional.linear(
            activation,
            state[f"actor.{layer_index}.weight"],
            state[f"actor.{layer_index}.bias"],
        )
        if position < len(layer_indices) - 1:
            activation = torch.relu(activation)
    return activation


def checkpoint_state(path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    assert isinstance(checkpoint, dict)
    assert "model_state_dict" in checkpoint
    return checkpoint


def verify_actor_equivalence(
    source_state: dict[str, torch.Tensor],
    expanded_state: dict[str, torch.Tensor],
    sample_count: int,
) -> list[float]:
    errors: list[float] = []
    for seed in (101, 202, 303):
        generator = torch.Generator().manual_seed(seed)
        observations = torch.randn(sample_count, 33, generator=generator)
        source_actions = actor_forward(source_state, observations)
        expanded_actions = actor_forward(expanded_state, observations)
        errors.append(float(torch.max(torch.abs(source_actions - expanded_actions))))
    assert max(errors) < 1.0e-6, errors
    return errors


def verify_mapping(path: Path) -> dict[str, Any]:
    mapping = json.loads(path.read_text())
    results = mapping["results"]
    assert mapping["repeats"] >= 4
    assert len(results) >= 24
    assert mapping["all_axis_signs_correct"]
    assert all(result["commanded_axis_sign_correct"] for result in results)
    assert sum(result["recovery_environment_collisions"] for result in results) == 0
    assert max(result["cross_axis_peak_ratio"] for result in results) < 0.20
    return {
        "repeats": mapping["repeats"],
        "trials": len(results),
        "collisions": 0,
        "max_cross_axis_peak_ratio": max(
            result["cross_axis_peak_ratio"] for result in results
        ),
    }


def verify_offline_profile(path: Path) -> dict[str, int]:
    profile = json.loads(path.read_text())
    sources = profile["sources"]
    inventory = {
        "jsonl_records": int(sources["jsonl_records"]),
        "rollout_files": int(sources["rollout_files"]),
        "control_tapes": int(sources["control_tapes"]),
    }
    assert all(count > 0 for count in inventory.values())
    return inventory


def main() -> int:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument(
        "--mapping",
        type=Path,
        default=repository.parent / "q2-bc-live/q2ppo/outputs/aigp_rate_mapping_4x.json",
    )
    parser.add_argument(
        "--profile", type=Path, default=repository / "outputs/aigp_offline_profile.json"
    )
    parser.add_argument("--training-envs", type=int, default=8192)
    parser.add_argument("--evaluation-attempts", type=int, default=256)
    parser.add_argument("--evaluation-seeds", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument(
        "--output", type=Path, default=repository / "outputs/aigp_transfer_preflight.json"
    )
    args = parser.parse_args()

    assert args.training_envs >= 4096
    assert args.evaluation_attempts >= 128
    assert len(set(args.evaluation_seeds)) >= 3
    assert args.source.is_file()
    assert args.expanded.is_file()
    assert args.mapping.is_file()
    assert args.profile.is_file()

    source_checkpoint = checkpoint_state(args.source)
    expanded_checkpoint = checkpoint_state(args.expanded)
    source_state: dict[str, torch.Tensor] = source_checkpoint["model_state_dict"]
    expanded_state: dict[str, torch.Tensor] = expanded_checkpoint["model_state_dict"]
    assert source_state["actor.0.weight"].shape == (512, 33)
    assert source_state["actor.6.weight"].shape == (4, 512)
    assert expanded_state["actor.0.weight"].shape == (512, 33)
    assert expanded_state["actor.8.weight"].shape == (4, 512)

    equivalence_errors = verify_actor_equivalence(source_state, expanded_state, 8192)
    for prefix in ("actor", "critic"):
        for statistic in ("_mean", "_var", "_std", "count"):
            key = f"{prefix}_obs_normalizer.{statistic}"
            assert torch.equal(source_state[key], expanded_state[key]), key
        assert float(expanded_state[f"{prefix}_obs_normalizer.count"]) > 1.0e8
    optimizer = expanded_checkpoint["optimizer_state_dict"]
    assert not optimizer["state"]
    assert int(expanded_checkpoint["iter"]) == 0

    disk = shutil.disk_usage(repository)
    assert disk.free >= 100 * 1024**3
    report = {
        "passed": True,
        "training_envs": args.training_envs,
        "evaluation_attempts_per_seed": args.evaluation_attempts,
        "evaluation_seeds": args.evaluation_seeds,
        "actor_equivalence_max_abs_error_by_seed": equivalence_errors,
        "normalizer_count": float(expanded_state["actor_obs_normalizer.count"]),
        "mapping": verify_mapping(args.mapping),
        "offline_inventory": verify_offline_profile(args.profile),
        "disk_free_gib": disk.free / 1024**3,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
