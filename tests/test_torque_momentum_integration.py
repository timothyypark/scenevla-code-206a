# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Recorded-speed momentum evaluator against an actual compiled rotor trajectory."""

import sys
from pathlib import Path

import numpy as np
import pytest
from cakeflight_numeric_sim.motor_dynamics import MotorPlantProfile

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/validation"))
from evaluate_torque_priors import JR, momentum_prediction, observed_windows
from native_motor_plant import NativeMotorQuadrotor, build_native


@pytest.mark.parametrize("drag", [0.0, 0.38])
def test_recorded_momentum_closes_under_time_step_refinement(
    tmp_path: Path, drag: float
) -> None:
    profile = MotorPlantProfile()
    library = build_native(tmp_path)
    hover = np.sqrt(
        profile.mass_kg * profile.gravity_mps2 / (4 * profile.thrust_coefficient)
    )
    errors = []
    for dt in [0.000125, 0.0000625]:
        plant = NativeMotorQuadrotor(profile, dt, library, drag)
        plant.rotor_speed[:] = hover
        plant.state.body_rate[0, 0] = 0.1
        plant.state.body_rate[0, 1] = -0.2
        plant.state.body_rate[0, 2] = 0.3
        count = round(1.8 / dt) + 1
        clock = np.arange(count) * dt
        rotor, rate = np.empty((count, 4)), np.empty((count, 3))
        for index, elapsed in enumerate(clock):
            rotor[index] = plant.rotor_speed[0].numpy()[
                [2, 1, 3, 0]
            ]  # hardware wire order
            rate[index] = plant.state.body_rate[0].numpy()
            target = hover * (
                1 + 0.04 * np.sin(2 * np.pi * 1.3 * elapsed + np.arange(4))
            )
            plant.step(target[None])
        data = {
            "time_s": clock,
            "rotor_speed_rad_s": rotor,
            "gyro_rad_s": rate,
            "voltage": np.full(count, 22.0),
            "acceleration_mps2": np.tile([0, 0, profile.gravity_mps2], (count, 1)),
        }
        windows = observed_windows(data, dt)
        truth = windows["rate"][:, -1] - windows["rate"][:, 0]
        predicted = momentum_prediction(windows, drag, JR)
        without_rotor = momentum_prediction(windows, drag, 0)
        error = float(np.linalg.norm(predicted - truth))
        assert error < 0.005
        assert np.linalg.norm(without_rotor - truth) > 25 * error
        errors.append(error)
    assert errors[1] < 0.65 * errors[0], errors
    print(f"ANGULAR_MOMENTUM_REFINEMENT drag={drag} error_norms={errors}")
