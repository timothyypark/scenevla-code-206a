# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Unit tests for the pure-torch quadrotor plant (drone_racer.dynamics)."""

import math

import pytest
import torch

from drone_racer.dynamics import (
    airspeed_thrust_blend,
    quadratic_drag_w,
    rate_loop_torque,
    rotor_lag_step,
    x_allocation_matrix,
)

ARM = 0.18
KM_KF = 0.05


@pytest.fixture
def alloc():
    return x_allocation_matrix(ARM, KM_KF, torch.device("cpu"))


def test_allocation_shape_and_invertible(alloc):
    assert alloc.shape == (4, 4)
    eye = alloc @ torch.linalg.inv(alloc)
    assert torch.allclose(eye, torch.eye(4), atol=1e-5)


def test_equal_thrusts_pure_collective(alloc):
    f = torch.full((4,), 2.5)
    wrench = alloc @ f
    assert wrench[0].item() == pytest.approx(10.0)
    assert torch.allclose(wrench[1:], torch.zeros(3), atol=1e-6)


def test_asymmetric_thrust_torque_signs(alloc):
    # rotors 0 and 3 sit at positive-x arms: extra thrust there -> +tau_x only.
    f = torch.tensor([3.0, 2.0, 2.0, 3.0])
    wrench = alloc @ f
    d = ARM / math.sqrt(2.0)
    assert wrench[1].item() == pytest.approx(2.0 * d)
    assert wrench[2].item() == pytest.approx(0.0, abs=1e-6)
    assert wrench[3].item() == pytest.approx(0.0, abs=1e-6)


def test_rate_loop_torque_sign_and_caps():
    inertia = torch.tensor([0.02, 0.02, 0.04])
    gain = torch.tensor([[10.0, 10.0, 5.0]])
    caps = torch.tensor([1.0, 1.0, 0.5])
    scale = torch.ones(1, 1)
    # rate below reference -> positive torque toward the reference
    tau = rate_loop_torque(torch.zeros(1, 3), torch.tensor([[1.0, 0.0, 0.0]]), gain, inertia, caps, scale)
    assert tau[0, 0] > 0 and tau[0, 1] == 0 and tau[0, 2] == 0
    # cap binds: acc = 10 rad/s^2 demanded, clamped to 1.0 -> tau = I * 1.0
    assert tau[0, 0].item() == pytest.approx(0.02 * 1.0)


def test_rotor_lag_converges_and_is_asymmetric():
    thrusts = torch.zeros(1, 4)
    cmd = torch.full((1, 4), 4.0)
    a_up, a_down = torch.full((1, 1), 0.5), torch.full((1, 1), 0.1)
    for _ in range(30):
        thrusts = rotor_lag_step(thrusts, cmd, a_up, a_down)
    assert torch.allclose(thrusts, cmd, atol=1e-3)
    # spool-down uses the slower alpha
    one_down = rotor_lag_step(cmd.clone(), torch.zeros(1, 4), a_up, a_down)
    assert torch.allclose(one_down, cmd * 0.9, atol=1e-6)


def test_airspeed_blend_preserves_differentials():
    thrusts = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    t_as = torch.full((1, 1), 2.5)
    out = airspeed_thrust_blend(thrusts, torch.full((1, 1), 100.0), t_as, vref=15.0, wmax=1.0)
    # at full blend the mean is pinned to t_as, differentials preserved
    assert out.mean().item() == pytest.approx(2.5)
    assert torch.allclose(out - out.mean(-1, keepdim=True), thrusts - thrusts.mean(-1, keepdim=True))
    # zero airspeed -> unchanged
    same = airspeed_thrust_blend(thrusts, torch.zeros(1, 1), t_as, vref=15.0, wmax=1.0)
    assert torch.allclose(same, thrusts)


def test_quadratic_drag_opposes_velocity():
    v = torch.tensor([[3.0, -4.0, 0.0]])
    f = quadratic_drag_w(v, torch.full((1, 1), 0.045), mass=1.5)
    assert (f * v).sum() < 0
    assert f[0, 0].item() == pytest.approx(-0.045 * 1.5 * 5.0 * 3.0)
    assert f[0, 2].item() == 0.0
