# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Measured all-up physical body with an explicit conservative collision envelope."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

from hardware.archer_b2_profile import ARCHER_B2_HARDWARE

ARCHER_B2_MASS = ARCHER_B2_HARDWARE.mass_kg
ARCHER_B2_INERTIA = ARCHER_B2_HARDWARE.inertia_kg_m2
ARCHER_B2_ENVELOPE = ARCHER_B2_HARDWARE.envelope_m
ARCHER_B2_ASSET = Path(__file__).parent / "drones/archer_b2/archer_b2.usda"

ARCHER_B2 = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ARCHER_B2_ASSET),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            enable_gyroscopic_forces=True,
            linear_damping=0.0,
            angular_damping=0.0,
            max_depenetration_velocity=2.0,
        ),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.35)),
)
