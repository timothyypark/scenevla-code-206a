# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Actual compiled plant trajectories compared with the independent Torch reference."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from cakeflight_numeric_sim.motor_dynamics import (
    BatchedMotorQuadrotor,
    MotorPlantProfile,
)

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/validation"))
from native_motor_plant import NativeMotorQuadrotor, build_native


@pytest.mark.parametrize("dt", [0.000125, 0.00025, 0.002])
@pytest.mark.parametrize("observed", [False, True])
def test_native_matches_motor_rigid_body_trajectory(
    tmp_path: Path, dt: float, observed: bool
) -> None:
    torch.set_num_threads(1)
    profile = MotorPlantProfile()
    if observed:
        profile = replace(
            profile,
            mass_kg=1.71,
            motor_tau_up_s=0.02449,
            motor_tau_down_s=0.03690,
            horizontal_linear_drag_per_s=0.33,
            vertical_linear_drag_per_s=0.08,
        )
    native = NativeMotorQuadrotor(profile, dt, build_native(tmp_path))
    reference = BatchedMotorQuadrotor(profile, dt=dt)
    hover = np.sqrt(
        profile.mass_kg * profile.gravity_mps2 / (4 * profile.thrust_coefficient)
    )
    for plant in (native, reference):
        plant.rotor_speed[:] = hover
        plant.state.position[:] = torch.tensor([1.0, -2.0, 3.0])
        plant.state.velocity[:] = torch.tensor([0.4, -0.1, 0.2])
        plant.state.body_rate[:] = torch.tensor([0.2, -0.3, 0.1])
        plant.wind_world[:] = torch.tensor([0.3, -0.2, 0.0])
    for step in range(2000):
        command = hover * (1 + 0.025 * np.sin(step * dt * 11 + np.arange(4)))
        reference.step(command[None])
        native.step(command[None])
        if step % 100 == 0 or step == 1999:
            for name in [
                "position",
                "velocity",
                "rotation_world_body",
                "body_rate",
                "time_s",
            ]:
                np.testing.assert_allclose(
                    getattr(native.state, name).numpy(),
                    getattr(reference.state, name).numpy(),
                    atol=2e-10,
                    rtol=2e-10,
                )
            np.testing.assert_allclose(
                native.rotor_speed, reference.rotor_speed, atol=2e-10, rtol=2e-10
            )
            np.testing.assert_allclose(
                native.specific_force_body,
                reference.specific_force_body,
                atol=2e-10,
                rtol=2e-10,
            )
