# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Convert a 106B ``q1_policy.npz`` export into a skrl PPO checkpoint.

The 106B project exports its trained DroneRace PPO actor as a torch-free
``.npz`` bundle (``export_policy_npz.py``): ``lin{i}_w/b`` hidden
Linear layers, ``ln{i}_w/b`` LayerNorms, ``mean_w/b`` head, ``log_std``, plus
``meta_*`` plant metadata. This script maps those arrays onto
:class:`drone_racer.training.skrl.models_106b.GaussianPolicy106B` and writes a checkpoint
loadable by ``drone_racer/training/skrl/play.py --checkpoint`` (and usable as a warm start
for ``drone_racer/training/skrl/train.py --checkpoint``).

The value network is freshly initialized — the npz carries no critic — so a
warm-started training run re-learns the critic (expect an initial adaptation
phase, as in the 106B project's own warm starts).

Usage (no Isaac Sim required)::

    python drone_racer/training/skrl/import_q1_npz.py checkpoints/q1_policy.npz \
        -o checkpoints/q1_policy_skrl.pt

Run from the repo root (or with the repo root on ``PYTHONPATH``).
"""

from __future__ import annotations

import argparse

import numpy as np
import torch


def convert(npz_path: str, output_path: str) -> dict:
    """Build skrl-format module state-dicts from a 106B npz bundle."""
    from gymnasium import spaces

    from drone_racer.training.skrl.models_106b import DeterministicValue106B, GaussianPolicy106B

    data = np.load(npz_path)

    # Reconstruct the architecture from the arrays themselves.
    hidden = []
    i = 0
    while f"lin{i}_w" in data:
        hidden.append(data[f"lin{i}_w"].shape[0])
        i += 1
    if not hidden:
        raise ValueError(f"{npz_path} contains no lin{{i}}_w hidden layers")
    obs_dim = int(data["lin0_w"].shape[1])
    act_dim = int(data["mean_w"].shape[0])
    layer_norm = "ln0_w" in data
    activation = str(data["meta_activation"]) if "meta_activation" in data else "relu"

    observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,))
    action_space = spaces.Box(low=-np.inf, high=np.inf, shape=(act_dim,))

    policy = GaussianPolicy106B(
        observation_space,
        action_space,
        device="cpu",
        hidden_units=hidden,
        activation=activation,
        layer_norm=layer_norm,
    )
    value = DeterministicValue106B(observation_space, action_space, device="cpu")

    # net layout per hidden block: [Linear, activation(, LayerNorm)]
    block = 3 if layer_norm else 2
    state = {}
    for j in range(len(hidden)):
        state[f"net.{j * block}.weight"] = torch.from_numpy(data[f"lin{j}_w"])
        state[f"net.{j * block}.bias"] = torch.from_numpy(data[f"lin{j}_b"])
        if layer_norm:
            state[f"net.{j * block + 2}.weight"] = torch.from_numpy(data[f"ln{j}_w"])
            state[f"net.{j * block + 2}.bias"] = torch.from_numpy(data[f"ln{j}_b"])
    state["mean_layer.weight"] = torch.from_numpy(data["mean_w"])
    state["mean_layer.bias"] = torch.from_numpy(data["mean_b"])
    state["log_std_parameter"] = torch.from_numpy(data["log_std"])

    policy.load_state_dict(state, strict=True)
    checkpoint = {"policy": policy.state_dict(), "value": value.state_dict()}
    torch.save(checkpoint, output_path)

    meta = {k: data[k].tolist() for k in data.files if k.startswith("meta_")}
    print(
        f"Wrote {output_path}: obs_dim={obs_dim}, action_dim={act_dim}, "
        f"hidden={hidden}, layer_norm={layer_norm}, activation={activation}"
    )
    if meta:
        print(f"Plant metadata (verify against the env/action config): {meta}")
    return checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("npz", help="q1_policy.npz exported by the 106B project")
    parser.add_argument("-o", "--output", required=True, help="output skrl checkpoint (.pt)")
    args = parser.parse_args()
    convert(args.npz, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
