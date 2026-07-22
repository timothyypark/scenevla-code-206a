# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""7-inch racing quad :class:`~isaaclab.assets.ArticulationCfg` (``main_flightstack`` naming).

Bundle: ``assets/drones/seven_in/`` — ``7_in_drone.usd`` (same internal layer names as
the 5-inch export), ``urdf/7_in_drone.urdf`` with scaled arm spacing / mass / inertia.

**Simulation:** uniform ``scale`` on spawn upsizes the 5-inch USD mesh/colliders.
``seven_in_physics`` scales MDP / flightstack masses and rotor models to match.
If Isaac also multiplies rigid-body mass when applying ``UsdFileCfg.scale``,
check the spawned body mass in Sim and either disable that behavior or drop the
duplicate scaling. Re-export USD from the URDF to bake geometry and mass once.

**Mounts:** ``body`` link + ``m1_joint``…``m4_joint`` match ``TiledCameraCfg`` /
``ImuCfg`` under ``Robot/body``.
"""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from drone_racer.assets.seven_in_physics import (
    SEVEN_IN_DEFAULT_PROP_SPIN,
    SEVEN_IN_LINEAR_SCALE,
)

_ASSETS_DIR = os.path.dirname(os.path.abspath(__file__))

# Backwards-compatible alias (mesh/collider spawn scale = linear homogeneous ratio).
SEVEN_IN_UNIFORM_SCALE: float = SEVEN_IN_LINEAR_SCALE

SEVEN_IN_DRONE = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=os.path.abspath(
            os.path.join(_ASSETS_DIR, "drones", "seven_in", "7_in_drone.usd")
        ),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=10.0 * SEVEN_IN_LINEAR_SCALE,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
        copy_from_source=False,
        scale=(
            SEVEN_IN_LINEAR_SCALE,
            SEVEN_IN_LINEAR_SCALE,
            SEVEN_IN_LINEAR_SCALE,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={".*": 0.0},
        joint_vel={
            "m1_joint": SEVEN_IN_DEFAULT_PROP_SPIN,
            "m2_joint": -SEVEN_IN_DEFAULT_PROP_SPIN,
            "m3_joint": SEVEN_IN_DEFAULT_PROP_SPIN,
            "m4_joint": -SEVEN_IN_DEFAULT_PROP_SPIN,
        },
    ),
    actuators={
        "dummy": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            stiffness=0.0,
            damping=0.0,
        ),
    },
)
