# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Semantic Isaac Lab environment config modules for drone racer tasks.

Each module defines ``DroneRacerEnvCfg`` / ``DroneRacerEnvCfg_PLAY`` for a
specific track or observation layout. Gymnasium IDs are registered in
``tasks.drone_racer.__init__`` pointing at these modules.
"""
