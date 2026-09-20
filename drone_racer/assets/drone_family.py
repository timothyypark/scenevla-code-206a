# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""5" / 7" / 9" drone family :class:`ArticulationCfg` factory.

One base geometry USD (``drones/seven_in/7_in_drone.usd``, which is the five-inch
mesh/collider bundle) is spawned at three linear scales — 1.00 / 1.45 / 1.86 —
to render the 5"/7"/9" airframes. The *physics* mass/inertia is size-correct
regardless of any spawn-scale mass quirk because
:func:`randomization.set_drone_body_physics` (or the per-env :func:`randomization.randomize_drone_body_physics`
"warp override") writes the :class:`DroneSpec` mass/inertia at startup/reset.
Pick a size for a training stage via the scene ``robot`` cfg + the matching
``set_body_physics`` spec name; randomize across the family with the warp DR.
"""

from __future__ import annotations

from drone_racer.randomization import events as randomization
import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from drone_racer.assets.drone_physics import DRONE_SPECS, DroneSpec

_ASSETS_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DRONE_USD = os.path.abspath(os.path.join(_ASSETS_DIR, "drones", "seven_in", "7_in_drone.usd"))


def _family_usd(name: str) -> str:
    """Physics-baked per-size USD (assets/generate_drone_family_usd.py), else base."""
    p = os.path.join(_ASSETS_DIR, "drones", "family", f"{name}_drone.usd")
    return os.path.abspath(p) if os.path.exists(p) else _BASE_DRONE_USD

# Visual prop spin at spawn, scaled ~1/sqrt(size) for a similar tip speed.
_BASE_PROP_SPIN = 200.0


def make_drone_cfg(spec: DroneSpec) -> ArticulationCfg:
    """Build an :class:`ArticulationCfg` for one drone size.

    Prefers the physics-baked per-size USD (geometry scale + correct mass/
    inertia authored in, spawned at scale 1.0). Falls back to the shared base
    geometry at ``spec.linear_scale``. Either way ``set_body_physics`` /
    ``randomize_drone_body_physics`` re-assert the exact plant at runtime, so
    physics is size-correct regardless of any spawn-scale mass quirk.
    """
    usd_path = _family_usd(spec.name)
    baked = usd_path != _BASE_DRONE_USD
    scale = 1.0 if baked else spec.linear_scale
    prop_spin = _BASE_PROP_SPIN * math.sqrt(1.0 / max(spec.linear_scale, 1e-3))
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=10.0 * spec.linear_scale,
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
            scale=(scale, scale, scale),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            joint_pos={".*": 0.0},
            joint_vel={
                "m1_joint": prop_spin,
                "m2_joint": -prop_spin,
                "m3_joint": prop_spin,
                "m4_joint": -prop_spin,
            },
        ),
        actuators={"dummy": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0.0, damping=0.0)},
    )


FIVE_IN_DRONE = make_drone_cfg(DRONE_SPECS["five_in"])
SEVEN_IN_DRONE = make_drone_cfg(DRONE_SPECS["seven_in"])
NINE_IN_DRONE = make_drone_cfg(DRONE_SPECS["nine_in"])

DRONE_FAMILY: dict[str, ArticulationCfg] = {
    "five_in": FIVE_IN_DRONE,
    "seven_in": SEVEN_IN_DRONE,
    "nine_in": NINE_IN_DRONE,
}
