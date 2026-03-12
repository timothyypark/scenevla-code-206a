# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Unit tests for the ``dynamics`` module (:class:`Allocation` and :class:`Motor`).

Run with::

    pytest tests/test_dynamics.py -v
"""

import pytest
import torch

from dynamics import Allocation, Motor

# TODO(ckwolfe): Parameterise fixtures so tests run across multiple num_envs values.


@pytest.fixture
def alloc():
    """Create a 2-env Allocation instance with representative coefficients."""
    num_envs = 2
    arm_length = 0.1
    thrust_coeff = 1e-6
    drag_coeff = 1e-7
    a = Allocation(num_envs, arm_length, thrust_coeff, drag_coeff)
    return a, num_envs


def test_allocation_matrix_shape(alloc):
    """Allocation matrix should be (num_envs, 4, 4)."""
    a, num_envs = alloc
    assert a._allocation_matrix.shape == (num_envs, 4, 4)


def test_compute_output_shape(alloc):
    """Compute should return (num_envs, 4) for thrust + 3 torques."""
    a, num_envs = alloc
    omega = torch.ones(num_envs, 4) * 1000.0
    result = a.compute(omega)
    assert result.shape == (num_envs, 4)


def test_balanced_spin_positive_thrust(alloc):
    """Equal rotor speeds must produce positive collective thrust."""
    a, num_envs = alloc
    omega = torch.ones(num_envs, 4) * 1000.0
    result = a.compute(omega)
    assert torch.all(result[:, 0] > 0)


def test_balanced_spin_zero_torques(alloc):
    """Equal rotor speeds should yield near-zero roll, pitch, and yaw torques."""
    a, num_envs = alloc
    omega = torch.ones(num_envs, 4) * 1000.0
    result = a.compute(omega)
    mx, my, mz = result[:, 1], result[:, 2], result[:, 3]
    assert torch.allclose(mx, torch.zeros_like(mx), atol=1e-9)
    assert torch.allclose(my, torch.zeros_like(my), atol=1e-9)
    assert torch.allclose(mz, torch.zeros_like(mz), atol=1e-9)


def test_asymmetric_thrust_produces_torque(alloc):
    """Unequal rotor speeds should produce non-zero body torques."""
    a, num_envs = alloc
    omega = torch.tensor([[1000.0, 500.0, 1000.0, 500.0]]).repeat(num_envs, 1)
    result = a.compute(omega)
    torques = result[:, 1:]
    assert torch.any(torch.abs(torques) > 1e-9)


@pytest.fixture
def motor():
    """Create a 2-env Motor with fast time-constant and unconstrained rate limits."""
    num_envs = 2
    return Motor(
        num_envs=num_envs,
        taus=[0.02, 0.02, 0.02, 0.02],
        init=[0.0, 0.0, 0.0, 0.0],
        max_rate=[1e6, 1e6, 1e6, 1e6],
        min_rate=[-1e6, -1e6, -1e6, -1e6],
        dt=0.01,
        use=True,
    ), num_envs


def test_motor_initial_state(motor):
    """Motor should initialise at zero angular velocity."""
    m, num_envs = motor
    assert m.omega.shape == (num_envs, 4)
    assert torch.allclose(m.omega, torch.zeros(num_envs, 4))


def test_motor_step_towards_reference(motor):
    """One step should move omega toward the reference but not overshoot."""
    m, num_envs = motor
    omega_ref = torch.ones(num_envs, 4) * 1000.0
    omega_new = m.compute(omega_ref)
    assert torch.all(omega_new > 0)
    assert torch.all(omega_new < 1000.0)


def test_motor_bypass_dynamics(motor):
    """With dynamics disabled, output must equal the reference exactly."""
    m, num_envs = motor
    m.use = False
    omega_ref = torch.ones(num_envs, 4) * 500.0
    omega_new = m.compute(omega_ref)
    assert torch.allclose(omega_new, omega_ref)


def test_motor_reset(motor):
    """Resetting env 0 should zero its omega while leaving env 1 untouched."""
    m, num_envs = motor
    omega_ref = torch.ones(num_envs, 4) * 1000.0
    m.compute(omega_ref)
    m.reset(torch.tensor([0]))
    assert torch.allclose(m.omega[0], torch.zeros(4))
    assert torch.all(m.omega[1] > 0)
