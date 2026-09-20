# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Alex's trusted Archer B2 measurements and explicit frame/rotor contract.

Physical inertias use the rectangular frame. The source YAML's adjusted
single-arm inertias are retained as planner metadata, never applied to PhysX.
"""

from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import yaml

PROFILE_PATH = Path(__file__).with_name("archer_b2.yaml")
PROFILE = yaml.safe_load(PROFILE_PATH.read_text())
CONVENTIONS = PROFILE["conventions"]
BETAFLIGHT_TO_CANONICAL = tuple(CONVENTIONS["betaflight_to_canonical"])


@dataclass(frozen=True)
class ArcherB2Hardware:
    """SI parameters of the measured aircraft, independent of simulator imports."""

    mass_kg: float = PROFILE["mass"]
    inertia_kg_m2: tuple[float, float, float] = tuple(
        PROFILE["physical"]["inertia_kg_m2"]
    )
    roll_arm_m: float = PROFILE["physical"]["roll_arm_m"]
    pitch_arm_m: float = PROFILE["physical"]["pitch_arm_m"]
    thrust_coefficient: float = PROFILE["physical"]["thrust_coefficient"]
    torque_coefficient_m: float = PROFILE["torque_coeff"]
    motor_tau_up_s: float = PROFILE["physical"]["motor_tau_up_s"]
    motor_tau_down_s: float = PROFILE["physical"]["motor_tau_down_s"]
    rotor_inertia_kg_m2: float = PROFILE["physical"]["rotor_inertia_kg_m2"]
    horizontal_linear_drag_per_s: float = PROFILE["drag_coeff"]
    torque_scale: tuple[float, float] = tuple(
        PROFILE["physical"]["hard_step_torque_scale"]
    )
    max_rates_rad_s: tuple[float, float, float] = (
        PROFILE["omega_max_xy"],
        PROFILE["omega_max_xy"],
        PROFILE["omega_max_z"],
    )
    max_thrust_to_weight: float = PROFILE["TWR_max"]
    min_rotor_thrust_n: float = PROFILE["thrust_min"]
    gravity_m_s2: float = 9.81
    envelope_m: tuple[float, float, float] = tuple(
        PROFILE["physical"]["collision_envelope_m"]
    )
    yaw_reaction_sign: tuple[float, float, float, float] = tuple(
        CONVENTIONS["yaw_reaction_sign"]
    )

    @property
    def max_total_thrust_n(self) -> float:
        return self.mass_kg * self.gravity_m_s2 * self.max_thrust_to_weight

    @property
    def min_rotor_speed_rad_s(self) -> float:
        return sqrt(self.min_rotor_thrust_n / self.thrust_coefficient)

    @property
    def max_rotor_speed_rad_s(self) -> float:
        """Equal-rotor equivalent of the measured sagging-pack TWR envelope."""
        return sqrt(self.max_total_thrust_n / (4 * self.thrust_coefficient))

    @property
    def hover_rotor_speed_rad_s(self) -> float:
        return sqrt(self.mass_kg * self.gravity_m_s2 / (4 * self.thrust_coefficient))

    @property
    def allocation(self) -> tuple[tuple[float, ...], ...]:
        """FLU wrench [T,roll,pitch,yaw] from FL,FR,RR,RL rotor thrusts."""
        roll = self.roll_arm_m * self.torque_scale[0]
        pitch = self.pitch_arm_m * self.torque_scale[1]
        return (
            (1.0, 1.0, 1.0, 1.0),
            (roll, -roll, -roll, roll),
            (-pitch, -pitch, pitch, pitch),
            tuple(self.torque_coefficient_m * sign for sign in self.yaw_reaction_sign),
        )


ARCHER_B2_HARDWARE = ArcherB2Hardware()
