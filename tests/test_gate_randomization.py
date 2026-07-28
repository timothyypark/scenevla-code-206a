# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""What gate randomization actually does to a track.

The event term (``mdp.events.randomize_gate_poses``) needs an Isaac runtime;
its arithmetic lives in :mod:`drone_racer.utils.gate_perturbation` and is
exercised here. What is worth asserting is not "it ran" -- the training smoke
test covers that -- but that the two error models behave differently from each
other, since that difference is the whole reason both exist: jitter is
independent per gate and does NOT grow with distance from the pad, while scale
is one number per environment that does.
"""
from __future__ import annotations

import math

import pytest
import torch

from drone_racer.utils.gate_perturbation import perturb_gate_poses

NUM_ENVS = 4096
NUM_GATES = 8
# A straight line of gates marching away from the pad, so "grows with distance"
# is readable straight off the gate index.
NOMINAL_POS = torch.zeros(NUM_ENVS, NUM_GATES, 3)
NOMINAL_POS[:, :, 1] = torch.arange(NUM_GATES, dtype=torch.float32) * 20.0
NOMINAL_QUAT = torch.zeros(NUM_ENVS, NUM_GATES, 4)
NOMINAL_QUAT[..., 0] = 1.0


def _run(**kwargs):
    torch.manual_seed(0)
    return perturb_gate_poses(NOMINAL_POS, NOMINAL_QUAT, **kwargs)


def test_defaults_leave_the_track_alone():
    """No ranges means no movement -- the term must be a true no-op by default."""
    pos, quat, scale = _run()
    assert torch.allclose(pos, NOMINAL_POS, atol=1e-6)
    assert torch.allclose(quat, NOMINAL_QUAT, atol=1e-6)
    assert torch.allclose(scale, torch.ones(NUM_ENVS), atol=1e-6)


def test_jitter_does_not_grow_with_distance_from_the_pad():
    """Shape error is uncorrelated along the course: every gate, same spread."""
    j = 1.0
    pos, _, _ = _run(pos_bounds=((-j, j), (-j, j), (-j, j)))
    per_gate_std = (pos - NOMINAL_POS).std(dim=0).mean(dim=1)
    expected = j / math.sqrt(3.0)  # std of U(-a, a)
    assert torch.allclose(per_gate_std, torch.full((NUM_GATES,), expected), atol=0.03)
    assert (per_gate_std[-1] / per_gate_std[1]).item() == pytest.approx(1.0, abs=0.1)


def test_scale_grows_with_distance_and_is_shared_by_every_gate():
    """Scale error is ONE draw per environment, so it is perfectly correlated
    across gates and displaces the far ones most -- the property per-gate
    jitter cannot imitate, and the reason both models are needed."""
    pos, _, scale = _run(scale_bounds=(0.9, 1.1))
    displacement = (pos - NOMINAL_POS).norm(dim=-1)
    # gate 7 sits 7x further out than gate 1, so it moves 7x as far
    ratio = displacement[:, 7].mean() / displacement[:, 1].mean()
    assert ratio.item() == pytest.approx(7.0, rel=0.02)
    # within one environment, every gate moved by the SAME factor
    factor = pos[:, 1:, 1] / NOMINAL_POS[:, 1:, 1]
    assert factor.std(dim=1).max().item() < 1e-5
    # and the factor handed back for the RSI rail is the one actually applied
    assert torch.allclose(scale, factor[:, 0], atol=1e-5)


def test_jitter_and_scale_compose_without_cancelling():
    pos, _, _ = _run(pos_bounds=((-1.0, 1.0),) * 3, scale_bounds=(0.9, 1.1))
    spread = (pos - NOMINAL_POS).norm(dim=-1).std(dim=0)
    assert spread[0] > 0.0  # gate at the pad still gets jitter
    assert spread[-1] > spread[1]  # far gate carries jitter AND scale


def test_yaw_rotates_about_world_z_only():
    limit = 0.3
    _, quat, _ = _run(yaw_bounds=(-limit, limit))
    assert torch.allclose(quat[..., 1:3], torch.zeros_like(quat[..., 1:3]), atol=1e-6)
    assert torch.allclose(quat.norm(dim=-1), torch.ones(NUM_ENVS, NUM_GATES), atol=1e-6)
    yaw = 2.0 * torch.atan2(quat[..., 3], quat[..., 0])
    assert yaw.min() > -limit - 1e-3 and yaw.max() < limit + 1e-3
    assert yaw.std().item() == pytest.approx(limit / math.sqrt(3.0), abs=0.01)


def test_yaw_composes_with_a_gate_that_is_already_turned():
    """Gates on a real track are not axis-aligned; the delta must compose with
    the nominal orientation rather than replace it."""
    base = math.radians(50.0)
    turned = torch.zeros(NUM_ENVS, NUM_GATES, 4)
    turned[..., 0] = math.cos(base / 2.0)
    turned[..., 3] = math.sin(base / 2.0)
    torch.manual_seed(0)
    _, quat, _ = perturb_gate_poses(NOMINAL_POS, turned, yaw_bounds=(-0.2, 0.2))
    yaw = 2.0 * torch.atan2(quat[..., 3], quat[..., 0])
    assert yaw.mean().item() == pytest.approx(base, abs=0.01)
    assert yaw.min() > base - 0.21 and yaw.max() < base + 0.21
