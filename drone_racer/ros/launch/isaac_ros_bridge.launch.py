# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""ROS 2 launch file for the Isaac Sim ROS bridge node.

Launches the ``isaac_ros_bridge_node`` executable from the
``isaac_ros_bridge`` package with screen output and TTY emulation.
"""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    """Generate a launch description with the Isaac ROS bridge node."""
    return LaunchDescription(
        [
            Node(
                package="isaac_ros_bridge",
                executable="isaac_ros_bridge_node",
                name="isaac_ros_bridge",
                output="screen",
                emulate_tty=True,
            )
        ]
    )
