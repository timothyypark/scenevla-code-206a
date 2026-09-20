# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""skrl models reproducing the 106B PPO actor/critic architecture.

The 106B stack (``omni_drones/learning/ppo/ppo.py``) builds its MLPs as
``Linear → activation → LayerNorm`` blocks (note: activation BEFORE the
LayerNorm) with a linear mean head and a state-independent learned log-std.
skrl's YAML model instantiator cannot express LayerNorm, so these explicit
Model classes are used instead via :class:`drone_racer.training.skrl.runner_106b.Runner106B`.

The parameter layout intentionally matches ``export_policy_npz.py``
of the 106B project so exported ``q1_policy.npz`` bundles map 1:1 onto
``net.{i}`` / ``mean_layer`` / ``log_std_parameter``
(see ``drone_racer/training/skrl/import_q1_npz.py``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model

_ACTIVATIONS = {
    "relu": nn.ReLU,
    "elu": nn.ELU,
    "leaky_relu": nn.LeakyReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}


def _make_mlp(input_dim: int, hidden_units: list[int], activation: str, layer_norm: bool) -> tuple[nn.Sequential, int]:
    """``Linear → activation → LayerNorm`` stack, 106B ``make_mlp`` order."""
    act_cls = _ACTIVATIONS[activation]
    layers: list[nn.Module] = []
    in_dim = input_dim
    for n in hidden_units:
        layers.append(nn.Linear(in_dim, n))
        layers.append(act_cls())
        if layer_norm:
            layers.append(nn.LayerNorm(n))
        in_dim = n
    return nn.Sequential(*layers), in_dim


class GaussianPolicy106B(GaussianMixin, Model):
    """Gaussian policy with the 106B actor architecture (LayerNorm MLP)."""

    def __init__(
        self,
        observation_space,
        action_space,
        device,
        hidden_units: list[int] = (256, 256),
        activation: str = "relu",
        layer_norm: bool = True,
        clip_actions: bool = False,
        clip_log_std: bool = True,
        min_log_std: float = -20.0,
        max_log_std: float = 2.0,
        initial_log_std: float = 0.0,
    ):
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions, clip_log_std, min_log_std, max_log_std)

        self.net, feat_dim = _make_mlp(self.num_observations, list(hidden_units), activation, layer_norm)
        self.mean_layer = nn.Linear(feat_dim, self.num_actions)
        self.log_std_parameter = nn.Parameter(initial_log_std * torch.ones(self.num_actions))

    def compute(self, inputs, role):
        mean = self.mean_layer(self.net(inputs["states"]))
        return mean, self.log_std_parameter, {}


class DeterministicValue106B(DeterministicMixin, Model):
    """Value function with the 106B critic architecture (LayerNorm MLP)."""

    def __init__(
        self,
        observation_space,
        action_space,
        device,
        hidden_units: list[int] = (512, 512, 512, 512),
        activation: str = "relu",
        layer_norm: bool = True,
        clip_actions: bool = False,
    ):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        self.net, feat_dim = _make_mlp(self.num_observations, list(hidden_units), activation, layer_norm)
        self.value_layer = nn.Linear(feat_dim, 1)

    def compute(self, inputs, role):
        return self.value_layer(self.net(inputs["states"])), {}
