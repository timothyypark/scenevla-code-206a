# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""ROS 2 bridge package for the Isaac Drone Racer simulator.

This package provides the real-time communication layer between Isaac Sim
and external autonomy stacks via ROS 2. Key modules:

- ``interface_node``: Main bridge node that runs the Isaac Lab environment
  and exposes drone state, camera, and ground-truth data over ROS topics
  while accepting RC/motor commands.
- ``sitl``: Betaflight Software-In-The-Loop bridge for testing with the
  real Betaflight firmware against the Isaac Sim physics engine.
"""
