# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Compiled single-vehicle motor plant, qualified against the frozen Torch model."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import torch
from cakeflight_numeric_sim.dynamics import QuadrotorState
from cakeflight_numeric_sim.motor_dynamics import MotorPlantProfile

from hardware.archer_b2_profile import ARCHER_B2_HARDWARE


def archer_motor_profile() -> MotorPlantProfile:
    """Adapt Alex's measurements to the numeric plant without changing its defaults."""
    hw = ARCHER_B2_HARDWARE
    return MotorPlantProfile(
        mass_kg=hw.mass_kg,
        inertia_kg_m2=hw.inertia_kg_m2,
        roll_arm_m=hw.roll_arm_m,
        pitch_arm_m=hw.pitch_arm_m,
        thrust_coefficient=hw.thrust_coefficient,
        torque_coefficient_m=hw.torque_coefficient_m,
        motor_tau_up_s=hw.motor_tau_up_s,
        motor_tau_down_s=hw.motor_tau_down_s,
        rotor_inertia_kg_m2=hw.rotor_inertia_kg_m2,
        horizontal_linear_drag_per_s=hw.horizontal_linear_drag_per_s,
        vertical_linear_drag_per_s=0.0,
        roll_pitch_torque_scale=hw.torque_scale,
        yaw_reaction_sign=hw.yaw_reaction_sign,
        gravity_mps2=hw.gravity_m_s2,
    )


def build_native(output: Path) -> Path:
    source = Path(__file__).with_suffix(".c")
    output.mkdir(parents=True, exist_ok=True)
    library = output / "motor_plant.so"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-fPIC",
            "-shared",
            str(source),
            "-lm",
            "-o",
            str(library),
        ],
        check=True,
    )
    (output / "compiler.txt").write_text(
        subprocess.check_output(["cc", "--version"], text=True)
    )
    return library


class NativeMotorQuadrotor:
    """Same state/parameter conventions; step mutates state without cloning it."""

    def __init__(
        self,
        profile: MotorPlantProfile,
        dt: float,
        library: Path,
        yaw_drag_per_s: float = 0.0,
    ) -> None:
        assert 0 < dt <= 0.005
        assert np.isfinite(yaw_drag_per_s) and yaw_drag_per_s >= 0
        self.profile, self.dt = profile, dt
        self.buffer = np.zeros(29, dtype=np.float64)
        self.buffer[6:15] = np.eye(3).ravel()
        shared = torch.from_numpy(self.buffer)
        self.state = QuadrotorState(
            shared[:3].view(1, 3),
            shared[3:6].view(1, 3),
            shared[6:15].view(1, 3, 3),
            shared[15:18].view(1, 3),
            shared[18:19],
        )
        self.rotor_speed = shared[19:23].view(1, 4)
        self.specific_force_body = shared[23:26].view(1, 3)
        self.wind_world = shared[26:29].view(1, 3)
        self.parameters = np.array(
            [
                profile.mass_kg,
                *profile.inertia_kg_m2,
                profile.roll_arm_m,
                profile.pitch_arm_m,
                profile.thrust_coefficient,
                profile.torque_coefficient_m,
                profile.motor_tau_up_s,
                profile.motor_tau_down_s,
                profile.rotor_inertia_kg_m2,
                profile.horizontal_linear_drag_per_s,
                profile.vertical_linear_drag_per_s,
                *profile.roll_pitch_torque_scale,
                profile.gravity_mps2,
                *profile.yaw_reaction_sign,
                yaw_drag_per_s,
            ],
            dtype=np.float64,
        )
        self.library = ctypes.CDLL(str(library.resolve()))
        pointer = ctypes.POINTER(ctypes.c_double)
        self.command = np.empty((1, 4), dtype=np.float64)
        self.state_pointer = self.buffer.ctypes.data_as(pointer)
        self.command_pointer = self.command.ctypes.data_as(pointer)
        self.parameter_pointer = self.parameters.ctypes.data_as(pointer)
        self.native_dt = ctypes.c_double(dt)
        self.function = self.library.motor_step
        self.function.argtypes = [pointer, pointer, pointer, ctypes.c_double]
        self.function.restype = None

    def step(self, target_rotor_speed: np.ndarray) -> None:
        assert target_rotor_speed.shape == (1, 4)
        assert np.isfinite(target_rotor_speed).all() and (target_rotor_speed >= 0).all()
        # Reuse pointer objects. ndarray -> ndpointer conversion on every call
        # creates cyclic ctypes ownership graphs and triggered long gen-2 GC.
        np.copyto(self.command, target_rotor_speed)
        self.function(
            self.state_pointer,
            self.command_pointer,
            self.parameter_pointer,
            self.native_dt,
        )
