#!/usr/bin/env python3
"""Adapt an incumbent actor to live handoffs while anchoring full-course actions."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import torch


def actor_layers(state: dict[str, torch.Tensor]) -> list[int]:
    return sorted(
        int(key.split(".")[1])
        for key in state
        if key.startswith("actor.") and key.endswith(".weight")
    )


def build_actor(
    state: dict[str, torch.Tensor], device: torch.device
) -> torch.nn.Sequential:
    indices = actor_layers(state)
    modules: list[torch.nn.Module] = []
    for position, index in enumerate(indices):
        weight = state[f"actor.{index}.weight"]
        layer = torch.nn.Linear(weight.shape[1], weight.shape[0])
        layer.weight.data.copy_(weight)
        layer.bias.data.copy_(state[f"actor.{index}.bias"])
        modules.append(layer)
        if position < len(indices) - 1:
            modules.append(torch.nn.ReLU())
    return torch.nn.Sequential(*modules).to(device)


def normalized_observation(
    observation: torch.Tensor, state: dict[str, torch.Tensor], device: torch.device
) -> torch.Tensor:
    mean = state["actor_obs_normalizer._mean"].to(device)
    std = state["actor_obs_normalizer._std"].to(device)
    return (observation.to(device) - mean) / (std + 1.0e-2)


def write_actor(
    checkpoint: dict[str, Any], actor: torch.nn.Sequential, output: Path
) -> None:
    result = copy.deepcopy(checkpoint)
    state: dict[str, torch.Tensor] = result["model_state_dict"]
    linear = [module for module in actor if isinstance(module, torch.nn.Linear)]
    for index, layer in zip(actor_layers(state), linear, strict=True):
        state[f"actor.{index}.weight"] = layer.weight.detach().cpu().clone()
        state[f"actor.{index}.bias"] = layer.bias.detach().cpu().clone()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output)


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=repository / "checkpoints/q2_aigp_transfer_best.pt",
    )
    parser.add_argument(
        "--live-data", type=Path, default=repository / "outputs/aigp_live_handoff_bc.pt"
    )
    parser.add_argument(
        "--anchor-data", type=Path, default=repository / "outputs/aigp_rail_bc.pt"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=repository / "outputs/live_handoff_distill"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--anchor-weight", type=float, default=2.0)
    parser.add_argument("--live-gates", type=int, nargs="+", default=(3, 4))
    parser.add_argument("--train-all-layers", action="store_true")
    parser.add_argument("--seed", type=int, default=51)
    args = parser.parse_args()
    assert args.checkpoint.is_file() and args.live_data.is_file()
    assert args.anchor_data.is_file() and args.epochs > 0 and args.batch_size > 0

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint: dict[str, Any] = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )
    state: dict[str, torch.Tensor] = checkpoint["model_state_dict"]
    live = torch.load(args.live_data, map_location="cpu", weights_only=False)
    anchor = torch.load(args.anchor_data, map_location="cpu", weights_only=False)
    live_obs = normalized_observation(live["observation"], state, device)
    live_target = live["expert_action"].to(device)
    live_gate = live["next_gate"].to(device)
    live_mask = torch.zeros_like(live_gate, dtype=torch.bool)
    for gate in args.live_gates:
        live_mask |= live_gate == gate
    assert bool(live_mask.any())
    live_obs = live_obs[live_mask]
    live_target = live_target[live_mask]
    anchor_obs = normalized_observation(anchor["observation"], state, device)

    actor = build_actor(state, device)
    incumbent = build_actor(state, device).eval()
    for parameter in incumbent.parameters():
        parameter.requires_grad_(False)
    with torch.inference_mode():
        anchor_target = incumbent(anchor_obs)
    linear_layers = [module for module in actor if isinstance(module, torch.nn.Linear)]
    assert linear_layers
    if not args.train_all_layers:
        for layer in linear_layers[:-1]:
            for parameter in layer.parameters():
                parameter.requires_grad_(False)
    trainable_parameters = [
        parameter for parameter in actor.parameters() if parameter.requires_grad
    ]
    assert trainable_parameters
    optimizer = torch.optim.Adam(trainable_parameters, lr=args.learning_rate)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    checkpoints = {1, 5, args.epochs}
    report: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        steps = max(len(live_obs), len(anchor_obs)) // args.batch_size + 1
        for _ in range(steps):
            live_index = torch.randint(
                len(live_obs), (args.batch_size,), generator=generator, device=device
            )
            anchor_index = torch.randint(
                len(anchor_obs), (args.batch_size,), generator=generator, device=device
            )
            live_loss = torch.nn.functional.mse_loss(
                actor(live_obs[live_index]), live_target[live_index]
            )
            anchor_loss = torch.nn.functional.mse_loss(
                actor(anchor_obs[anchor_index]), anchor_target[anchor_index]
            )
            loss = live_loss + args.anchor_weight * anchor_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            live_mse = float(torch.nn.functional.mse_loss(actor(live_obs), live_target))
            anchor_mse = float(
                torch.nn.functional.mse_loss(actor(anchor_obs), anchor_target)
            )
            anchor_max = float((actor(anchor_obs) - anchor_target).abs().max())
        metrics: dict[str, float | int] = {
            "epoch": epoch,
            "live_expert_mse": live_mse,
            "anchor_mse": anchor_mse,
            "anchor_max_abs": anchor_max,
        }
        report.append(metrics)
        print(json.dumps(metrics), flush=True)
        if epoch in checkpoints:
            write_actor(checkpoint, actor, args.output_dir / f"model_epoch_{epoch}.pt")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
