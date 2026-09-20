# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Seven-inch parameters derived from the five-inch reference.

**Not uniform linear scaling.**  We use one *geometric* length ratio
:math:`s` = ``SEVEN_IN_LINEAR_SCALE`` (~7\"/5\" class).  Different quantities scale
with different powers of :math:`s` (homogeneous solid / similar props assumption):

* Lengths (arm offsets, joint :math:`z`, camera boom, depenetration velocity): × :math:`s`
* Prop disk area and reactive yaw drag coef: × :math:`s^2`
* Mass (constant density): × :math:`s^3`
* Body inertia (:math:`I \\sim m\\,\\ell^2`): × :math:`s^5`
* Thrust coef and max thrust (fixed max TWR vs five_in at same :math:`\\omega_{max}`):
  × :math:`m_7/m_5` (equals :math:`s^3` here because :math:`m_7/m_5 = s^3`)

Real airframes violate “homogeneous blob” scaling (battery mass fraction, motor Kv,
stiffness, etc.).  Treat this as a **consistent sim baseline**; tune from logs.

Reference YAML: ``assets/drone_params/five_in_drone.yaml``.  Consumers: ``seven_in_drone``,
``mdp.ControlActionCfg``, ``base_track``, ``_sim.yaml`` ``drone_physics``.
"""

from __future__ import annotations

import math

# 7" / 5" nominal ratio (= seven_in arm_xy / five_in arm_xy, 0.128/0.0883 ≈ 1.45).
SEVEN_IN_LINEAR_SCALE: float = 1.45

_S = SEVEN_IN_LINEAR_SCALE
_S2 = _S * _S
_S3 = _S * _S * _S
_S5 = _S**5

# --- five_in URDF (assets/drones/five_in/urdf/5_in_drone.urdf) ----------------
_F5_URDF_MASS = 0.5
_F5_URDF_IXX = 0.003
_F5_URDF_IYY = 0.003
_F5_URDF_IZZ = 0.006
_F5_ARM_XY = 0.0883
_F5_JOINT_Z = 0.015

# --- seven_in URDF / sim rigid body (homogeneous) -----------------------------
SEVEN_IN_URDF_MASS: float = round(_F5_URDF_MASS * _S3, 3)
SEVEN_IN_URDF_IXX: float = _F5_URDF_IXX * _S5
SEVEN_IN_URDF_IYY: float = _F5_URDF_IYY * _S5
SEVEN_IN_URDF_IZZ: float = _F5_URDF_IZZ * _S5
SEVEN_IN_ARM_XY: float = _F5_ARM_XY * _S
SEVEN_IN_JOINT_Z: float = _F5_JOINT_Z * _S

# Flightstack / Allocation: arm_length / sqrt(2) = planar COM–hub distance = sqrt(2)*arm_xy.
SEVEN_IN_ARM_LENGTH: float = 2.0 * SEVEN_IN_ARM_XY

# Sim uses the same AUW as the scaled URDF body mass (homogeneous frame + equipment scale).
SEVEN_IN_SIM_MASS: float = SEVEN_IN_URDF_MASS

# Rotor thrust: preserve max TWR vs five_in — F_max,7 / (m_7 g) = F_max,5 / (m_5 g).
# With same ω_max, T = k ω² ⇒ k_7 = k_5 * (m_7/m_5).
_F5_THRUST_COEF_REF = 4.8e-7
_MASS_RATIO_7_OVER_5: float = SEVEN_IN_SIM_MASS / _F5_URDF_MASS
SEVEN_IN_THRUST_COEF: float = _F5_THRUST_COEF_REF * _MASS_RATIO_7_OVER_5

# Reactive yaw torque coefficient ∝ prop disk area (five-in base, scale up to seven).
_F5_DRAG_REF = 2.0e-9
SEVEN_IN_DRAG_COEF: float = _F5_DRAG_REF * _S2


def seven_in_hover_omega(mass_kg: float, thrust_coef: float) -> float:
    """Per-rotor rad/s near hover: sqrt(m*g / (4 * thrust_coef))."""
    return float(math.sqrt(max(0.0, mass_kg * 9.81 / (4.0 * thrust_coef))))


SEVEN_IN_INIT_ROTORS: float = seven_in_hover_omega(SEVEN_IN_SIM_MASS, SEVEN_IN_THRUST_COEF)

# Thrust envelope @ ω_max: five_in uses 4·k_5·ω² = 48 N total @ m_5 → TWR = 48/(m_5 g).
_F5_MAX_TOTAL_THRUST = 4.0 * _F5_THRUST_COEF_REF * 5000.0**2
SEVEN_IN_MAX_TOTAL_THRUST: float = _F5_MAX_TOTAL_THRUST * _MASS_RATIO_7_OVER_5
SEVEN_IN_MAX_MOTOR_THRUST: float = SEVEN_IN_MAX_TOTAL_THRUST / 4.0
SEVEN_IN_U1_MAX: float = SEVEN_IN_MAX_TOTAL_THRUST
SEVEN_IN_HOVER_THRUST: float = SEVEN_IN_SIM_MASS * 9.81

# Visual prop spin at spawn: similar tip speed → ω ∝ 1/s for larger radius; use sqrt(s) blend.
SEVEN_IN_DEFAULT_PROP_SPIN: float = 200.0 * math.sqrt(_S)

# Camera boom on scaled body (same relative placement as pre-scale 0.14 / 0.05 m).
SEVEN_IN_CAMERA_OFFSET_POS: tuple[float, float, float] = (0.14 * _S, 0.0, 0.05 * _S)
