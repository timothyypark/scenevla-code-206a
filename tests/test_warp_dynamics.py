# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Unit tests for the Warp wind field (``mdp/warp_dynamics.py``).

All kernels run on Warp's ``"cpu"`` device — no CUDA required. Run with::

    pytest tests/test_warp_dynamics.py -v
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# Load without importing the mdp package __init__ (which pulls IsaacLab).
_ROOT = Path(__file__).resolve().parent.parent
_PATH = _ROOT / "tasks" / "drone_racer" / "mdp" / "warp_dynamics.py"
_spec = importlib.util.spec_from_file_location("_test_warp_dynamics", _PATH)
wd = importlib.util.module_from_spec(_spec)
sys.modules["_test_warp_dynamics"] = wd
_spec.loader.exec_module(wd)

NUM_ENVS = 8
ALL_IDS = torch.arange(NUM_ENVS)
RANGES = dict(
    mean_speed=(1.0, 4.0),
    gust_amp=(0.5, 2.0),
    wavelength=(2.0, 6.0),
    frequency=(0.3, 1.0),
)


def make_field(seed: int = 7) -> "wd.WindField":
    field = wd.WindField(NUM_ENVS, "cpu", seed)
    field.resample(ALL_IDS, **RANGES)
    return field


@pytest.fixture
def positions():
    torch.manual_seed(0)
    return torch.randn(NUM_ENVS, 3) * 10.0


def test_deterministic_under_fixed_seed(positions):
    """Two fields built with the same seed produce identical wind."""
    a = make_field(seed=7).velocity(positions, t=0.4)
    b = make_field(seed=7).velocity(positions, t=0.4)
    assert torch.equal(a, b)


def test_seed_changes_field(positions):
    """A different seed produces a different gust field."""
    a = make_field(seed=7).velocity(positions, t=0.4)
    b = make_field(seed=8).velocity(positions, t=0.4)
    assert not torch.allclose(a, b)


def test_wind_varies_over_position():
    """The same env sees different wind at different positions."""
    field = make_field()
    at_origin = field.velocity(torch.zeros(NUM_ENVS, 3), t=0.0)
    far = field.velocity(torch.ones(NUM_ENVS, 3) * 5.0, t=0.0)
    assert not torch.allclose(at_origin, far)


def test_wind_varies_over_time(positions):
    """The same position sees different wind at different times."""
    field = make_field()
    assert not torch.allclose(field.velocity(positions, t=0.0), field.velocity(positions, t=0.7))


def test_resample_is_per_env(positions):
    """Resampling env 0 changes only env 0's wind."""
    field = make_field()
    before = field.velocity(positions, t=0.2)
    field.resample(torch.tensor([0]), **RANGES)
    after = field.velocity(positions, t=0.2)
    assert not torch.allclose(before[0], after[0])
    assert torch.equal(before[1:], after[1:])


def test_zero_amplitude_zero_force(positions):
    """A field with zero mean wind and zero gusts exerts no force on a
    stationary body."""
    field = wd.WindField(NUM_ENVS, "cpu", seed=3)
    field.resample(ALL_IDS, mean_speed=(0.0, 0.0), gust_amp=(0.0, 0.0), wavelength=(2.0, 6.0), frequency=(0.3, 1.0))
    wind = field.velocity(positions, t=1.3)
    force = wd.drag_force(wind - torch.zeros(NUM_ENVS, 3), rho=1.204, cd=0.9, area=0.066)
    assert torch.equal(wind, torch.zeros(NUM_ENVS, 3))
    assert torch.equal(force, torch.zeros(NUM_ENVS, 3))


def test_force_opposes_relative_velocity():
    """Drag pushes the body downwind: F is parallel to v_rel = wind - body_vel,
    so in still air it opposes the body's velocity."""
    torch.manual_seed(1)
    body_vel = torch.randn(NUM_ENVS, 3) * 8.0
    force = wd.drag_force(-body_vel, rho=1.204, cd=0.9, area=0.066)
    assert torch.all((force * body_vel).sum(dim=-1) < 0.0)
    # Magnitude is quadratic: |F| = 0.5*rho*cd*A*|v|^2.
    expected = 0.5 * 1.204 * 0.9 * 0.066 * body_vel.norm(dim=-1) ** 2
    assert torch.allclose(force.norm(dim=-1), expected, rtol=1e-5)


def test_drag_area_proxy():
    """Area proxy is the motor-to-motor footprint (2*arm_xy)^2."""
    spec = SimpleNamespace(arm_xy=0.128)
    assert wd.drag_area(spec) == pytest.approx(0.256**2)
