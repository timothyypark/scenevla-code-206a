# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Setuptools configuration for the ``isaac_drone_racer`` package.

Reads package metadata from ``extension.toml`` so that version, author, and
description stay in a single source of truth.
"""

from pathlib import Path

import toml
from setuptools import find_packages, setup

EXTENSION_PATH = Path(__file__).resolve().parent
EXTENSION_TOML_DATA = toml.load(EXTENSION_PATH / "extension.toml")
pkg = EXTENSION_TOML_DATA["package"]

setup(
    name="isaac_drone_racer",
    packages=find_packages(
        include=[
            "drone_racer",
            "drone_racer.*",
            "maps",
            "maps.*",
            "hardware",
            "hardware.*",
            "train",
            "train.*",
            "flightstack_sim",
            "flightstack_sim.*",
            "drone_vla",
            "drone_vla.*",
        ]
    ),
    author=pkg["author"],
    maintainer=pkg["maintainer"],
    url=pkg["repository"],
    version=pkg["version"],
    description=pkg["description"],
    keywords=pkg["keywords"],
    license="Proprietary",
    include_package_data=True,
    package_data={
        "flightstack_sim": ["viewer.html"],
        "drone_racer": ["envs/agents/*.yaml"],
        "maps": ["**/*.yaml", "**/*.json", "assets/**/*"],
        "hardware": [
            "drones/archer_b2/dual_camera_v6/*",
            "drones/archer_b2/dual_camera_v6/textures/*",
            "*.yaml",
            "drone_params/*.yaml",
            "drones/**/*",
            "calibrations/**/*",
            "dynamics/*.c",
        ],
    },
    python_requires=">=3.11",
    classifiers=[
        "Natural Language :: English",
        "Programming Language :: Python :: 3.11",
        "Isaac Sim :: 5.1.0",
    ],
    entry_points={
        "console_scripts": [
            "isaac_ros_bridge_node = drone_racer.ros.interface_node:main",
        ],
    },
    zip_safe=False,
)
