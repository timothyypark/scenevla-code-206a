# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""RSL-RL workflow — the recurrent (Q2 GRU) training path.

``train.py`` / ``play.py`` mirror the skrl workflow scripts but run RSL-RL's
``OnPolicyRunner`` with the ``ActorCriticRecurrent`` (GRU) agent configured in
:mod:`drone_racer.envs.agents.rsl_rl_ppo_cfg`. See ``docs/q2_vision_plan.md``
§4.3 for why the recurrent core is required.
"""
