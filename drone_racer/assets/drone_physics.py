# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Multi-size drone physics specifications (5" / 7" / 9" class).

Single source of truth for the *physical* plant of each drone size, derived
from the five-inch reference airframe by homogeneous-solid scaling laws (the
same relations documented in :mod:`assets.seven_in_physics`):

* length  (arm offset)      : :math:`\\ell \\propto s`
* mass    (constant density): :math:`m \\propto s^3`
* inertia (:math:`m\\ell^2`): :math:`I \\propto s^5`
* thrust coef / max thrust  : :math:`\\propto s^3` (fixed max TWR at same ω_max)
* reactive yaw drag coef    : :math:`\\propto s^2` (prop disk area)

The *controller* (``mdp.RateControlAction``) assumes the drone's mass/inertia;
the *physics body* spawned from USD must be forced to match (the 7" USD ships
the un-rescaled 0.5 kg 5" body — see :func:`randomization.set_drone_body_physics`). This
module gives both sides a common definition and enables per-env physics
randomization across a continuous size range ("warp override" DR).

Reference: ``assets/drones/five_in/urdf/5_in_drone.urdf``.
"""

from __future__ import annotations

from drone_racer.randomization import events as randomization
import math
from dataclasses import dataclass

# --- five-inch reference (URDF) ----------------------------------------------
_F5_MASS = 0.5
_F5_IXX = 0.003
_F5_IYY = 0.003
_F5_IZZ = 0.006
_F5_ARM_XY = 0.0883
_F5_JOINT_Z = 0.015
_F5_THRUST_COEF = 4.8e-7
_F5_DRAG_COEF = 2.0e-9
_F5_MAX_TOTAL_THRUST = 4.0 * _F5_THRUST_COEF * 5000.0**2  # 48 N @ ω=5000 rad/s

# Linear size ratios vs the five-inch base. 7" uses the measured arm ratio
# 0.128/0.0883 = 1.45; 9" extrapolates arm-consistently (~(9/7)*1.45).
SCALE_FIVE_IN = 1.00
SCALE_SEVEN_IN = 1.45
SCALE_NINE_IN = 1.86


# Thrust-to-weight the ported CTBR *controller* commands (Iris-matched, the
# value that trained the winning Q1 policy — mdp.RateControlActionCfg
# thrust_to_weight_max). This is the control envelope, NOT the airframe's raw
# capability (a real 5"/7" racer airframe is TWR ~10 via max_total_thrust).
CONTROL_TWR_IRIS = 1.61


@dataclass(frozen=True)
class DroneSpec:
    """Physical parameters of one drone size (SI units).

    ``mass`` is the all-up total; ``ixx/iyy/izz`` are the body diagonal inertia
    the CTBR rate loop is tuned against — these are the two quantities the
    physics body MUST match the controller on. ``max_total_thrust`` is the raw
    airframe four-rotor envelope (informational); the controller instead caps
    collective thrust at ``control_twr * mass * g``.
    """

    name: str
    linear_scale: float
    mass: float
    ixx: float
    iyy: float
    izz: float
    arm_xy: float
    joint_z: float
    thrust_coef: float
    drag_coef: float
    max_total_thrust: float
    control_twr: float = CONTROL_TWR_IRIS

    @property
    def inertia_diag(self) -> tuple[float, float, float]:
        return (self.ixx, self.iyy, self.izz)

    @property
    def hover_thrust(self) -> float:
        return self.mass * 9.81

    @property
    def control_max_thrust(self) -> float:
        """Collective-thrust envelope the controller actually commands (N)."""
        return self.control_twr * self.hover_thrust

    @property
    def hover_thrust_fraction(self) -> float:
        """Hover collective-thrust stick in [-1, 1] under the controller.

        Depends only on ``control_twr`` (mass cancels): ``2/twr - 1``. For the
        Iris-matched 1.61 this is +0.24 — the value a correct plant must hover
        at (the 0.83 kg mis-spawn hovers near -0.33).
        """
        return 2.0 / self.control_twr - 1.0

    @classmethod
    def from_scale(cls, name: str, s: float, control_twr: float = CONTROL_TWR_IRIS) -> "DroneSpec":
        s2, s3, s5 = s * s, s**3, s**5
        return cls(
            name=name,
            linear_scale=s,
            mass=round(_F5_MASS * s3, 4),
            ixx=_F5_IXX * s5,
            iyy=_F5_IYY * s5,
            izz=_F5_IZZ * s5,
            arm_xy=_F5_ARM_XY * s,
            joint_z=_F5_JOINT_Z * s,
            thrust_coef=_F5_THRUST_COEF * s3,
            drag_coef=_F5_DRAG_COEF * s2,
            max_total_thrust=_F5_MAX_TOTAL_THRUST * s3,
            control_twr=control_twr,
        )


FIVE_IN = DroneSpec.from_scale("five_in", SCALE_FIVE_IN)
SEVEN_IN = DroneSpec.from_scale("seven_in", SCALE_SEVEN_IN)
NINE_IN = DroneSpec.from_scale("nine_in", SCALE_NINE_IN)

# --- Program vehicles --------------------------------------------------------
# "a2rl" (A2RL 7-inch racing quad) and "aigp" (Neros Technologies AIGP
# vehicle) are SEPARATE competition airframes that today both start from the
# seven-inch scaling baseline above. They get distinct named specs so each
# line tunes independently as measurements land: system-id's plant.yaml
# (system-id/README.md fit — affine thrust ~4.9 T/W static, ~2.4x realized
# body rate, per-axis lag/latency) will re-center "aigp" without touching
# the A2RL line. Camera calibrations live in assets/cameras.py.
A2RL = DroneSpec.from_scale("a2rl", SCALE_SEVEN_IN)
AIGP = DroneSpec.from_scale("aigp", SCALE_SEVEN_IN)

DRONE_SPECS: dict[str, DroneSpec] = {s.name: s for s in (FIVE_IN, SEVEN_IN, NINE_IN, A2RL, AIGP)}


def interpolate_spec(s: float, name: str = "interp") -> DroneSpec:
    """A continuous DroneSpec at arbitrary linear scale ``s`` (for per-env DR)."""
    return DroneSpec.from_scale(name, s)


if __name__ == "__main__":  # quick sanity dump
    for spec in DRONE_SPECS.values():
        print(
            f"{spec.name:9s} s={spec.linear_scale:.2f} m={spec.mass:.3f}kg "
            f"I=({spec.ixx:.4f},{spec.iyy:.4f},{spec.izz:.4f}) "
            f"airframe_Tmax={spec.max_total_thrust:.1f}N ctrl_Tmax={spec.control_max_thrust:.1f}N "
            f"hover_stick={spec.hover_thrust_fraction:+.3f}"
        )
