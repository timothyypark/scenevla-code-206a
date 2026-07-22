# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Isaac Drone Racer — RL-based drone racing with IsaacLab.

Importing this package registers all ``Isaac-Drone-Racer-*`` Gymnasium
environments (see :mod:`drone_racer.envs`). Subpackages:

* :mod:`drone_racer.assets` — drone/gate/floor assets and camera configs.
* :mod:`drone_racer.mdp` — actions, observations, rewards, events, terminations.
* :mod:`drone_racer.envs` — env configclasses, agent YAMLs, gym registrations.
* :mod:`drone_racer.tracks` — track YAMLs and the procedural track generator.
* :mod:`drone_racer.dynamics` — motor/allocation/attitude/rate models.
* :mod:`drone_racer.rl` — skrl train/play/eval entry points and 106B models.
* :mod:`drone_racer.ros` — ROS 2 bridge node, launch helpers, play scripts.
* :mod:`drone_racer.utils` — logging, plotting, W&B/HF, eval layout helpers.
* :mod:`drone_racer.tools` — track conversion and dataset-generation CLIs.
"""

from . import envs  # noqa: F401  (registers gym environments)
