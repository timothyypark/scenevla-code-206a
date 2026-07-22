# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

import glob
from setuptools import setup

package_name = "isaac_ros_bridge"

setup(
    name=package_name,
    version="0.0.1",
    py_modules=["interface_node"],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob.glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    author="C.K. Wolfe",
    author_email="noreply@example.com",
    maintainer="C.K. Wolfe",
    maintainer_email="noreply@example.com",
    description="ROS 2 bridge node for Isaac Drone Racer.",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "interface_node = interface_node:main",
            "isaac_ros_bridge_node = interface_node:main",
        ],
    },
)

