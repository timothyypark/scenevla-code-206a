#!/usr/bin/env python3
# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Widen a checkpoint's input layer to accept appended observation dimensions.

The relative-pose fine-tune keeps the flying policy's image-corner observation
and APPENDS ``gate_ego`` (14 dims) to it. This inserts matching zero-weight
columns into the actor and critic input layers and extends the observation
normalizers, so the widened policy is bit-identical in behaviour to the source
(it ignores the new dims) and starts flying at the source's completion rate --
then learns to use the persistent gate estimate during fine-tuning.

Policy obs: 14 dims appended at the END -> actor input grows N_pol -> N_pol+14.
Critic obs is [policy, critic_group]; the 14 land between them, so critic input
grows by inserting 14 columns at index N_pol.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def widen(src: Path, dst: Path, n_new: int, policy_dim: int) -> None:
    ck = torch.load(src, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]

    def pad_linear_cols(w: torch.Tensor, at: int, n: int) -> torch.Tensor:
        left, right = w[:, :at], w[:, at:]
        zeros = torch.zeros(w.shape[0], n, dtype=w.dtype)
        return torch.cat([left, zeros, right], dim=1)

    def pad_vec(v: torch.Tensor, at: int, n: int, fill: float) -> torch.Tensor:
        # v is (1, D)
        left, right = v[:, :at], v[:, at:]
        block = torch.full((v.shape[0], n), fill, dtype=v.dtype)
        return torch.cat([left, block, right], dim=1)

    # actor: append at the end of the policy vector.
    sd["actor.0.weight"] = pad_linear_cols(sd["actor.0.weight"], policy_dim, n_new)
    sd["actor_obs_normalizer._mean"] = pad_vec(sd["actor_obs_normalizer._mean"], policy_dim, n_new, 0.0)
    sd["actor_obs_normalizer._var"] = pad_vec(sd["actor_obs_normalizer._var"], policy_dim, n_new, 1.0)
    sd["actor_obs_normalizer._std"] = pad_vec(sd["actor_obs_normalizer._std"], policy_dim, n_new, 1.0)

    # critic: input is [policy, critic_group]; insert the 14 at index policy_dim.
    sd["critic.0.weight"] = pad_linear_cols(sd["critic.0.weight"], policy_dim, n_new)
    sd["critic_obs_normalizer._mean"] = pad_vec(sd["critic_obs_normalizer._mean"], policy_dim, n_new, 0.0)
    sd["critic_obs_normalizer._var"] = pad_vec(sd["critic_obs_normalizer._var"], policy_dim, n_new, 1.0)
    sd["critic_obs_normalizer._std"] = pad_vec(sd["critic_obs_normalizer._std"], policy_dim, n_new, 1.0)

    ck["model_state_dict"] = sd
    torch.save(ck, dst)
    print(f"actor.0.weight  -> {tuple(sd['actor.0.weight'].shape)}")
    print(f"critic.0.weight -> {tuple(sd['critic.0.weight'].shape)}")
    print(f"wrote {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--n-new", type=int, default=14)
    ap.add_argument("--policy-dim", type=int, default=33)
    a = ap.parse_args()
    widen(a.src, a.dst, a.n_new, a.policy_dim)
