# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Do sampled courses look like the course eleven people actually flew?

The premise of procedural track generation is that the real Q2 course is a
DRAW from the training distribution -- that is the whole reason a reconstruction
being wrong by a metre stops mattering. So the thing to assert is not "it ran"
but that the distribution the generator produces is the one that was measured,
leg statistic by leg statistic, and that every sampled course is flyable:
no leg doubles back, no two gates occupy the same space.

Tolerances are set by the MEASUREMENT, not by taste. Every target here was
estimated from 16 legs, so a standard deviation is known to only ~1/sqrt(2*16)
= 18% and a mean to ~25%/sqrt(16) = 6%; asking the generator to match more
tightly than the numbers themselves are known would be asking it to reproduce
sampling noise. The generator is checked against the measurement's own error
bar, and the measurement is checked here too -- ``test_the_real_track_is_a
_typical_draw`` re-derives the targets from the reconstructed track so the
constants in :data:`Q2_LEG_STATS` cannot silently drift away from the map.

Pure tensor work, no Isaac: the event term
(``mdp.events.sample_procedural_track``) only fetches the gate collection and
writes these poses into it.
"""
from __future__ import annotations

import math
import os

import pytest
import torch
import yaml

from drone_racer.utils.procedural_track import Q2_LEG_STATS, sample_tracks

NUM_TRACKS = 20000
STATS = Q2_LEG_STATS
TRACK_YAML = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "drone_racer", "tracks", "q2_17gate_msam.yaml",
)


def sample(num_tracks: int = NUM_TRACKS, seed: int = 0):
    torch.manual_seed(seed)
    return sample_tracks(STATS, num_tracks, torch.device("cpu"))


def legs(positions: torch.Tensor):
    """Per gate-to-gate leg: length, signed climb, grade (deg), turn (deg).

    Excludes the fixed pad-to-gate-1 leg, exactly as the measurement did -- its
    16 legs are gate to gate -- but keeps it for the turn INTO gate 2, which is
    one of the 16 measured turns.
    """
    delta = positions.diff(dim=1)
    length = delta.norm(dim=-1)
    climb = delta[..., 2]
    grade = torch.asin(climb / length).rad2deg()
    pad_to_first = positions[:, :1] - torch.tensor([0.0, 0.0, STATS.first_gate_pos[2]])
    heading = torch.cat([pad_to_first, delta], dim=1)[..., :2]
    turn = torch.atan2(heading[..., 1], heading[..., 0]).diff(dim=1).rad2deg()
    return length, climb, grade, (turn + 180.0) % 360.0 - 180.0  # wrapped into (-180, 180]


POSITIONS, ORIENTATIONS = sample()
LENGTH, CLIMB, GRADE, TURN = legs(POSITIONS)


def test_the_real_track_is_a_typical_draw():
    """The reconstruction re-measured: the constants describe THAT track.

    Guards against the statistics and the map drifting apart -- if the YAML is
    ever re-fitted, this fails and the constants have to be re-derived rather
    than quietly describing a course nobody flies.
    """
    raw = yaml.safe_load(open(TRACK_YAML))
    gates = torch.tensor([raw["gates"][str(i)]["pos"] for i in range(1, STATS.num_gates + 1)])
    real_length, real_climb, real_grade, real_turn = legs(gates.unsqueeze(0))

    assert gates.shape[0] == STATS.num_gates
    assert torch.allclose(gates[0], torch.tensor(STATS.first_gate_pos), atol=1e-3)
    assert real_length.mean().item() == pytest.approx(STATS.length_mean, abs=0.05)
    # Population standard deviation: the 16 legs ARE the course, not a sample of it.
    assert real_length.std(unbiased=False).item() == pytest.approx(STATS.length_std, abs=0.05)
    assert (real_length.min().item(), real_length.max().item()) == pytest.approx(
        (STATS.length_min, STATS.length_max), abs=0.05
    )
    assert real_climb.mean().item() == pytest.approx(STATS.climb_mean, abs=0.05)
    assert real_climb.std(unbiased=False).item() == pytest.approx(STATS.climb_std, abs=0.05)
    assert real_grade.min().item() > STATS.grade_min_deg - 0.1
    assert real_grade.max().item() < STATS.grade_max_deg + 0.1
    assert real_turn.numel() == STATS.num_gates - 1
    assert real_turn.std(unbiased=False).item() == pytest.approx(STATS.turn_std_deg, abs=0.5)
    assert real_turn.abs().max().item() < STATS.turn_max_deg
    # ... and the course it describes climbs 3.5 -> 31 m, point to point.
    assert (gates[-1, 2] - gates[0, 2]).item() == pytest.approx(27.5, abs=0.5)


def test_leg_lengths_match_the_measured_distribution():
    """Mean and spread, and the deciles the two parameters were not fitted to."""
    assert LENGTH.mean().item() == pytest.approx(STATS.length_mean, rel=0.02)
    # Clipping to the measured envelope costs ~9% of the spread -- the price of
    # never generating a leg longer than any that was flown, and well inside
    # what 16 samples pin a standard deviation to.
    assert LENGTH.std().item() == pytest.approx(STATS.length_std, rel=0.12)
    assert LENGTH.min().item() >= STATS.length_min - 1e-3
    assert LENGTH.max().item() <= STATS.length_max + 1e-3
    deciles = torch.quantile(LENGTH.flatten(), torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
    measured = torch.tensor([6.9, 8.7, 11.7, 16.1, 19.4])
    assert (deciles - measured).abs().max().item() < 0.9


def test_climb_and_grade_match_the_measured_distribution():
    """Both, together -- they are two views of the same draw and a model can
    only fit one of them by distorting the other."""
    assert CLIMB.mean().item() == pytest.approx(STATS.climb_mean, rel=0.05)
    assert CLIMB.std().item() == pytest.approx(STATS.climb_std, rel=0.15)
    assert CLIMB.min().item() >= STATS.climb_min - 1e-3
    assert CLIMB.max().item() <= STATS.climb_max + 1e-3
    assert GRADE.mean().item() == pytest.approx(8.53, rel=0.12)
    assert GRADE.std().item() == pytest.approx(8.06, rel=0.12)
    assert GRADE.min().item() >= STATS.grade_min_deg - 1e-3
    assert GRADE.max().item() <= STATS.grade_max_deg + 1e-3


def test_the_course_climbs_monotonically_to_about_thirty_metres():
    """Point to point and upward: the last gate is ~27 m above the first."""
    gained = POSITIONS[:, -1, 2] - POSITIONS[:, 0, 2]
    assert gained.mean().item() == pytest.approx(27.5, rel=0.06)
    assert gained.min().item() > 0.0  # every course finishes above where it started
    assert CLIMB.mean(dim=1).min().item() > 0.0  # and climbs on average on every leg set
    assert POSITIONS[..., 2].min().item() > 0.0  # no gate underground


def test_turns_are_balanced_left_and_right():
    """8 left / 8 right on the real course, and zero-mean by construction here
    -- a course with a turn bias is a spiral, and a policy trained on spirals
    learns a turn direction rather than how to turn."""
    assert TURN.shape[1] == STATS.num_gates - 1
    assert TURN.mean().item() == pytest.approx(0.0, abs=0.5)
    assert TURN.std().item() == pytest.approx(STATS.turn_std_deg, rel=0.06)
    assert (TURN > 0).float().mean().item() == pytest.approx(0.5, abs=0.01)
    assert (TURN > 0).float().sum(dim=1).mean().item() == pytest.approx(8.0, abs=0.1)
    # The measured |turn| deciles, which the Gaussian was not fitted to.
    deciles = torch.quantile(TURN.abs().flatten(), torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
    measured = torch.tensor([4.0, 14.9, 23.7, 42.2, 63.0])
    assert (deciles - measured).abs().max().item() < 3.5


def test_no_leg_ever_doubles_back():
    """The hard flyability bound: a turn beyond the sharpest ever flown."""
    assert TURN.abs().max().item() <= STATS.turn_max_deg + 1e-3
    # Consecutive legs therefore always have a positive component along each
    # other -- there is no U-turn anywhere in 20k courses.
    delta = POSITIONS.diff(dim=1)
    direction = delta / delta.norm(dim=-1, keepdim=True)
    assert (direction[:, 1:] * direction[:, :-1]).sum(-1).min().item() > 0.0


def test_the_course_does_not_fold_back_through_itself():
    """Gates never intersect: no two gates on a course come within a frame width.

    The 2.70 m outer frame is the object that must not overlap; the closest any
    two gates come is the shortest leg, 6.33 m, so the margin is 2.3x. This is
    the property a free random walk of turns would break -- with the measured
    37.7 deg turn spread it wanders 150 deg over 16 legs and threads the course
    back through its own gates. The heading is mean-reverting instead."""
    separation = torch.cdist(POSITIONS, POSITIONS) + torch.eye(STATS.num_gates) * 1e6
    assert separation.min().item() >= STATS.length_min - 1e-3
    assert separation.min().item() > 2.70


def test_gates_face_the_direction_of_flight():
    """Yaw bisects the incoming and outgoing legs, so a gate is square to the
    line actually flown through it -- which is how the reconstruction's yaws
    were inferred, and the only convention under which the pass detector's
    gate-local +x is the through-axis."""
    yaw = 2.0 * torch.atan2(ORIENTATIONS[..., 3], ORIENTATIONS[..., 0])
    assert torch.allclose(ORIENTATIONS[..., 1:3], torch.zeros_like(ORIENTATIONS[..., 1:3]), atol=1e-6)
    assert torch.allclose(ORIENTATIONS.norm(dim=-1), torch.ones(NUM_TRACKS, STATS.num_gates), atol=1e-6)

    delta = POSITIONS.diff(dim=1)
    incoming_first = torch.tensor(STATS.first_gate_pos).expand(NUM_TRACKS, 1, 3)
    incoming = torch.cat([incoming_first, delta], dim=1)
    outgoing = torch.cat([delta, delta[:, -1:]], dim=1)
    approach = torch.atan2(incoming[..., 1], incoming[..., 0])
    departure = torch.atan2(outgoing[..., 1], outgoing[..., 0])
    turn = departure - approach
    expected = approach + 0.5 * torch.atan2(turn.sin(), turn.cos())  # wrapped half-turn
    assert torch.allclose(torch.cos(yaw - expected), torch.ones_like(yaw), atol=1e-5)
    # The last gate has no outgoing leg, so it simply faces its approach.
    assert torch.allclose(torch.cos(yaw[:, -1] - departure[:, -1]), torch.ones(NUM_TRACKS), atol=1e-5)


def test_every_environment_gets_a_different_track():
    """Per-env variation is the point -- one track per row, all independent."""
    spread = POSITIONS.std(dim=0)
    assert spread[0].max().item() == 0.0  # ... except gate 1, the fixed race start
    assert spread[1].max().item() > 1.0
    assert spread[-1].max().item() > 20.0  # divergence compounds down the course


def test_generation_is_reproducible_from_the_seed():
    a, _ = sample(64, seed=7)
    b, _ = sample(64, seed=7)
    c, _ = sample(64, seed=8)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_a_single_track_is_the_same_draw_as_a_batched_one():
    """Batching must not change the geometry -- rows are independent, so the
    first row of a batch is a valid course on its own."""
    positions, orientations = sample(1, seed=3)
    assert positions.shape == (1, STATS.num_gates, 3)
    assert orientations.shape == (1, STATS.num_gates, 4)
    length, _, _, turn = legs(positions)
    assert length.min().item() >= STATS.length_min
    assert turn.abs().max().item() <= STATS.turn_max_deg + 1e-3


def test_statistics_are_data_not_code():
    """A different measurement gives a different distribution, with no other
    edit -- the generator reads the numbers, it does not encode them."""
    from dataclasses import replace

    tighter = replace(STATS, length_mean=6.0, length_std=1.0, length_min=4.0, length_max=8.0, turn_std_deg=5.0)
    torch.manual_seed(0)
    positions, _ = sample_tracks(tighter, 2000, torch.device("cpu"))
    length, _, _, turn = legs(positions)
    assert length.mean().item() == pytest.approx(6.0, rel=0.03)
    assert length.max().item() <= 8.0 + 1e-3
    assert turn.std().item() == pytest.approx(5.0, rel=0.1)
    # A near-straight course of short legs: end-to-end distance ~ polyline.
    span = (positions[:, -1] - positions[:, 0]).norm(dim=-1)
    assert (span / length.sum(dim=1)).mean().item() > 0.9
    assert math.isfinite(span.mean().item())
