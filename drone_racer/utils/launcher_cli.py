# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Isaac Lab CLI helpers — GPU-first defaults for Isaac Sim."""

from __future__ import annotations

from isaaclab.app import AppLauncher

from drone_racer.utils.torch_device import default_sim_device


def add_isaac_launcher_args(parser) -> None:
    """Register AppLauncher args and default ``--device`` to CUDA when available."""
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(device=default_sim_device())
