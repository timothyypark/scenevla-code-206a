# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Export a skrl PPO checkpoint to the torch-free .npz the AI-GP pilot expects.

Inverse of ``import_q1_npz.py``: maps the 106B-architecture skrl policy
(``net.{3j}``/``net.{3j+2}``/``mean_layer``/``log_std_parameter``) onto the
flat npz layout consumed by ``policy_pilot.py``'s ``NumpyActor``
(``lin{i}_w/b``, ``ln{i}_w/b``, ``mean_w/b``, ``log_std``, ``meta_*``).

The ``meta_*`` plant metadata defaults match ``RateControlActionCfg`` — the
plant the Isaac-Drone-Racer-Q1-106B-v7 task trains against. If you change
the task's rate poles / acc caps / spawn coverage, pass the overrides.

Usage (plain python, no Isaac needed)::

    python drone_racer/training/skrl/export_policy_npz.py \
        logs/skrl/drone_racer_106b/<run>/checkpoints/best_agent.pt \
        -o checkpoints/q2_policy.npz
"""

from __future__ import annotations

import argparse

import numpy as np
import torch


def export(
    checkpoint_path: str,
    output_path: str,
    *,
    activation: str = "relu",
    rate_poles: tuple[float, float, float] | None = None,
    rate_acc_caps: tuple[float, float, float] | None = None,
    clip_actions: bool = False,
    spawn_z_down: float = 1.8,
) -> dict:
    # Plant metadata defaults come from the training plant itself — never let
    # this exporter's copy drift from RateControlActionCfg (system-id will
    # re-center that cfg; the exported meta_* must follow automatically).
    from drone_racer.mdp.ctbr_actions import RateControlActionCfg

    _plant = RateControlActionCfg()
    rate_poles = rate_poles or _plant.rate_poles
    rate_acc_caps = rate_acc_caps or _plant.rate_acc_caps
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    policy = ckpt["policy"] if "policy" in ckpt else ckpt

    # Discover hidden blocks: Linear at net.{3j}, LayerNorm at net.{3j+2}.
    out: dict[str, np.ndarray] = {}
    j = 0
    while f"net.{3 * j}.weight" in policy:
        out[f"lin{j}_w"] = policy[f"net.{3 * j}.weight"].numpy().astype(np.float32)
        out[f"lin{j}_b"] = policy[f"net.{3 * j}.bias"].numpy().astype(np.float32)
        ln_w = f"net.{3 * j + 2}.weight"
        if ln_w in policy:
            out[f"ln{j}_w"] = policy[ln_w].numpy().astype(np.float32)
            out[f"ln{j}_b"] = policy[f"net.{3 * j + 2}.bias"].numpy().astype(np.float32)
        j += 1
    if j == 0:
        raise ValueError(
            f"No 'net.0.weight' in checkpoint (keys: {list(policy)[:10]}) — "
            "expected a GaussianPolicy106B state dict."
        )
    out["mean_w"] = policy["mean_layer.weight"].numpy().astype(np.float32)
    out["mean_b"] = policy["mean_layer.bias"].numpy().astype(np.float32)
    out["log_std"] = policy["log_std_parameter"].numpy().astype(np.float32)

    out["meta_activation"] = np.array(activation)
    out["meta_rate_poles"] = np.asarray(rate_poles, dtype=np.float32)
    out["meta_rate_acc_caps"] = np.asarray(rate_acc_caps, dtype=np.float32)
    out["meta_clip_actions"] = np.array(bool(clip_actions))
    out["meta_spawn_z_down"] = np.float32(spawn_z_down)

    np.savez(output_path, **out)
    hidden = [out[f"lin{i}_w"].shape[0] for i in range(j)]
    print(
        f"Wrote {output_path}: obs_dim={out['lin0_w'].shape[1]}, "
        f"action_dim={out['mean_w'].shape[0]}, hidden={hidden}, "
        f"rate_poles={list(rate_poles)}, acc_caps={list(rate_acc_caps)}, "
        f"clip_actions={clip_actions}, spawn_z_down={spawn_z_down}"
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint", help="skrl checkpoint (.pt) with a 106B-architecture policy")
    parser.add_argument("-o", "--output", required=True, help="output .npz path")
    parser.add_argument("--activation", default="relu")
    parser.add_argument("--rate-poles", default="14.961,11.331,2.559")
    parser.add_argument("--rate-acc-caps", default="25,30,1.4")
    parser.add_argument("--clip-actions", action="store_true")
    parser.add_argument("--spawn-z-down", type=float, default=1.8)
    args = parser.parse_args()
    export(
        args.checkpoint,
        args.output,
        activation=args.activation,
        rate_poles=tuple(float(x) for x in args.rate_poles.split(",")),
        rate_acc_caps=tuple(float(x) for x in args.rate_acc_caps.split(",")),
        clip_actions=args.clip_actions,
        spawn_z_down=args.spawn_z_down,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
