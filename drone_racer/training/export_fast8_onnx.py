#!/usr/bin/env python3
"""Export the trained actor to ONNX for the deployment sim.

Only the ACTOR is exported. The critic reads 56 privileged dims that exist
solely inside the simulator and is discarded at deploy, which is the entire
point of the asymmetric setup.

The exported graph is:

    input   obs[33]  float32
    output  act[4]   float32   (roll_rate, pitch_rate, yaw_rate, collective)

with the observation normalizer folded in, so the caller passes raw
observations and gets the same action the trainer would.

    obs = [ gravity_b(3) | gyro_b(3) | vel_b(3)
            | gate_uv(12) | next_gate_uv(12) ]

**The caller must supply `next_gate_uv`, and the race does not send it.**
Across all 17,906 recorded frames of the eleven laps the detector's ``corners``
field is always exactly four points — one gate, never two. Those 12 dims have
to be RECONSTRUCTED at deploy, by projecting the known track map's next gate
through the camera model using the estimated pose:

    next_gate_uv = project(map[next_gate].corners, est_pose, camera_intrinsics)

Every input to that is available online — the track config is known, the pose
comes from ``att`` plus ``est.p`` — so this is arithmetic, not ground truth. It
is the same reconstruction ``q2former.track.RouteGuide`` already performs. Its
accuracy is bounded by ``est.p``, which is exactly the error the domain
randomization is there to cover.

Usage::

    python drone_racer/training/export_fast8_onnx.py --checkpoint checkpoints/q2_fast8_best.pt
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn


class ExportedActor(nn.Module):
    """Normalizer folded into the actor MLP, so the graph takes raw obs."""

    def __init__(self, layers: nn.Sequential, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.layers = layers
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.layers((obs - self.mean) / self.std)


def build(sd: dict) -> tuple[nn.Module, int]:
    """Rebuild every ReLU actor layer encoded in the checkpoint state dict."""
    idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("actor.")})
    mods: list[nn.Module] = []
    for n, i in enumerate(idx):
        w, b = sd[f"actor.{i}.weight"], sd[f"actor.{i}.bias"]
        lin = nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data, lin.bias.data = w.clone(), b.clone()
        mods.append(lin)
        if n < len(idx) - 1:
            mods.append(nn.ReLU())  # Q2Fast8RunnerCfg activation="relu"
    obs_dim = sd[f"actor.{idx[0]}.weight"].shape[1]
    return nn.Sequential(*mods), obs_dim


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default=None, help="Default: <checkpoint>.onnx")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    layers, obs_dim = build(sd)

    mean = sd.get("actor_obs_normalizer._mean", torch.zeros(1, obs_dim)).clone()
    std = sd.get("actor_obs_normalizer._std", torch.ones(1, obs_dim)).clone()
    std = std.clamp_min(1e-6)
    model = ExportedActor(layers, mean, std).eval()

    out = args.out or os.path.splitext(args.checkpoint)[0] + ".onnx"
    dummy = torch.zeros(1, obs_dim)
    torch.onnx.export(
        model, dummy, out,
        input_names=["obs"], output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        opset_version=17,
    )

    with torch.inference_mode():
        ref = model(dummy)
    print(f"exported {out}")
    print(f"  obs dim   : {obs_dim}   (gravity 3 | gyro 3 | vel 3 | gate_uv 12 | next_gate_uv 12)")
    print(f"  act dim   : {ref.shape[-1]}   (roll_rate, pitch_rate, yaw_rate, collective)")
    print(f"  actor     : {sum(p.numel() for p in layers.parameters()):,} params")
    print(f"  zero-obs action: {[round(v, 4) for v in ref[0].tolist()]}")
    print("\nNOTE: next_gate_uv (12 dims) is NOT in the race telemetry and must be")
    print("      reconstructed by projecting the known map's next gate through the")
    print("      camera model at the estimated pose. See this file's docstring.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
