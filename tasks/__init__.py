# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Task package for the Isaac Drone Racer extension.

Discovers and imports all task configuration sub-packages while excluding
internal MDP modules that should not be registered as standalone configs.
"""

from isaaclab_tasks.utils import import_packages

_BLACKLIST_PKGS = [".mdp"]
import_packages(__name__, _BLACKLIST_PKGS)
