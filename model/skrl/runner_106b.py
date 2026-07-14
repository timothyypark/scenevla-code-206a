# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""skrl Runner extension that supports the 106B LayerNorm model classes.

skrl's YAML model instantiator cannot express the 106B ``Linear → activation
→ LayerNorm`` architecture, so agent configs may declare::

    models:
      policy:
        class: GaussianPolicy106B
        ...
      value:
        class: DeterministicValue106B
        ...

and this runner builds those classes explicitly. Configs using the standard
skrl classes fall through to the stock :class:`skrl.utils.runner.torch.Runner`
behaviour unchanged, so it is safe to use this runner everywhere.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping

from skrl.utils.runner.torch import Runner

from .models_106b import DeterministicValue106B, GaussianPolicy106B

_CUSTOM_MODELS = {
    "gaussianpolicy106b": GaussianPolicy106B,
    "deterministicvalue106b": DeterministicValue106B,
}


class Runner106B(Runner):
    """Runner that resolves the custom 106B model classes and PPO subclass."""

    def _component(self, name: str):
        """Map the ``PPO`` agent class to :class:`DecoupledActorCriticPPO`.

        The 106B trainer used separate actor/critic optimizers + grad-clips and
        an action_dim-scaled policy loss; skrl's stock PPO does not. Returning
        the subclass here (while ``_DEFAULT_CONFIG`` still resolves to skrl's
        PPO default) makes every PPO run through this runner use the 106B
        variant, with no change to the agent-cfg build path.
        """
        if name.lower() == "ppo":
            from .decoupled_ppo import DecoupledActorCriticPPO

            return DecoupledActorCriticPPO
        return super()._component(name)

    def _generate_models(self, env, cfg: Mapping[str, Any]):
        models_cfg = cfg.get("models", {})
        custom_roles = {
            role
            for role, role_cfg in models_cfg.items()
            if isinstance(role_cfg, dict)
            and str(role_cfg.get("class", "")).lower() in _CUSTOM_MODELS
        }
        if not custom_roles:
            return super()._generate_models(env, cfg)

        device = env.device
        models: dict[str, dict[str, Any]] = {"agent": {}}
        for role in [k for k in models_cfg if k != "separate"]:
            role_cfg = copy.deepcopy(models_cfg[role])
            class_name = str(role_cfg.pop("class")).lower()
            if class_name not in _CUSTOM_MODELS:
                raise ValueError(
                    f"Model role '{role}' uses class '{class_name}', which cannot be "
                    "mixed with 106B custom models in the same config."
                )
            model_class = _CUSTOM_MODELS[class_name]
            models["agent"][role] = model_class(
                observation_space=env.observation_space,
                action_space=env.action_space,
                device=device,
                **self._process_cfg(role_cfg),
            )

        # Same post-processing as the stock runner: init + broadcast setup.
        for role, model in models["agent"].items():
            model.init_state_dict(role)

        return models
