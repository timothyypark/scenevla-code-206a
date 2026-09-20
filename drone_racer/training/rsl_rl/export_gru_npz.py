# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Export an rsl_rl ActorCriticRecurrent (GRU) checkpoint to a torch-free
.npz for the AI-GP pilot's NumpyActor (GRU-aware variant).

Layout written (actor path only):
  gru_wi (3H, obs)   gru_wh (3H, H)   gru_bi (3H,)   gru_bh (3H,)
  lin{i}_w/b         MLP hidden layers after the GRU
  mean_w/b           final action head
  log_std            per-action log stddev
  meta_*             plant metadata, identical semantics to
                     drone_racer/training/skrl/export_policy_npz.py

Usage (plain python + torch, no Isaac needed)::

    python drone_racer/training/rsl_rl/export_gru_npz.py \
        logs/rsl_rl/drone_racer_q2_gru/<run>/model_2000.pt \
        -o checkpoints/q2_gru_policy.npz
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
    if rate_poles is None or rate_acc_caps is None:
        # Import ctbr_actions.py directly by path: going through the package
        # __init__ drags in IsaacLab (needs the omni kernel), which this
        # torch-only exporter must not require.
        import importlib.util
        import pathlib
        import re

        src = (pathlib.Path(__file__).resolve().parents[2]
               / "mdp" / "ctbr_actions.py").read_text()
        m_p = re.search(r"rate_poles[^=]*=\s*\(([^)]+)\)", src)
        m_c = re.search(r"rate_acc_caps[^=]*=\s*\(([^)]+)\)", src)
        if not (m_p and m_c):
            raise ValueError("could not parse rate_poles/rate_acc_caps from "
                             "ctbr_actions.py — pass them explicitly")
        rate_poles = rate_poles or tuple(
            float(x) for x in m_p.group(1).split(","))
        rate_acc_caps = rate_acc_caps or tuple(
            float(x) for x in m_c.group(1).split(","))

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    out: dict[str, np.ndarray] = {}
    for src, dst in (
        ("memory_a.rnn.weight_ih_l0", "gru_wi"),
        ("memory_a.rnn.weight_hh_l0", "gru_wh"),
        ("memory_a.rnn.bias_ih_l0", "gru_bi"),
        ("memory_a.rnn.bias_hh_l0", "gru_bh"),
    ):
        if src not in sd:
            raise ValueError(f"missing {src} — not an ActorCriticRecurrent GRU"
                             f" checkpoint? keys: {list(sd)[:8]}")
        out[dst] = sd[src].numpy().astype(np.float32)

    # actor MLP: Sequential Linear/ReLU pairs -> actor.0, actor.2, ..., last
    # Linear is the mean head.
    idxs = sorted(
        {int(k.split(".")[1]) for k in sd if k.startswith("actor.")
         and k.endswith(".weight")}
    )
    if not idxs:
        raise ValueError("no actor.* layers in checkpoint")
    for j, li in enumerate(idxs[:-1]):
        out[f"lin{j}_w"] = sd[f"actor.{li}.weight"].numpy().astype(np.float32)
        out[f"lin{j}_b"] = sd[f"actor.{li}.bias"].numpy().astype(np.float32)
    last = idxs[-1]
    out["mean_w"] = sd[f"actor.{last}.weight"].numpy().astype(np.float32)
    out["mean_b"] = sd[f"actor.{last}.bias"].numpy().astype(np.float32)
    out["log_std"] = sd["log_std"].numpy().astype(np.float32)

    out["meta_activation"] = np.array(activation)
    out["meta_rate_poles"] = np.asarray(rate_poles, dtype=np.float32)
    out["meta_rate_acc_caps"] = np.asarray(rate_acc_caps, dtype=np.float32)
    out["meta_clip_actions"] = np.array(bool(clip_actions))
    out["meta_spawn_z_down"] = np.float32(spawn_z_down)

    np.savez(output_path, **out)
    hidden = [out[f"lin{j}_w"].shape[0] for j in range(len(idxs) - 1)]
    print(
        f"Wrote {output_path}: obs_dim={out['gru_wi'].shape[1]}, "
        f"gru_hidden={out['gru_wh'].shape[1]}, mlp={hidden}, "
        f"action_dim={out['mean_w'].shape[0]}, "
        f"rate_poles={list(rate_poles)}, acc_caps={list(rate_acc_caps)}"
    )
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("checkpoint")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--activation", default="relu")
    p.add_argument("--rate-poles", default=None)
    p.add_argument("--rate-acc-caps", default=None)
    p.add_argument("--clip-actions", action="store_true")
    p.add_argument("--spawn-z-down", type=float, default=1.8)
    a = p.parse_args()
    export(
        a.checkpoint,
        a.output,
        activation=a.activation,
        rate_poles=(tuple(float(x) for x in a.rate_poles.split(","))
                    if a.rate_poles else None),
        rate_acc_caps=(tuple(float(x) for x in a.rate_acc_caps.split(","))
                       if a.rate_acc_caps else None),
        clip_actions=a.clip_actions,
        spawn_z_down=a.spawn_z_down,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
