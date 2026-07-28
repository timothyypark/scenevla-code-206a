# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Race tracks drawn from the STATISTICS of eleven human laps, not from one map.

The Q2 reconstruction is not the course. Measured against the very laps it was
built from, only 53% of 182 real gate crossings fall inside the opening it
credits, at the best of three competing z conventions -- a ~1 m disagreement
with its own demonstration rail. Training on it asks a policy to memorise a
geometry we know is wrong by an amount we cannot pin down.

So train on the distribution instead. Every environment gets its own course,
sampled from the per-leg statistics of the eleven laps, and the real course
becomes one draw from the training distribution rather than the ground truth.
A map error inside the spread of that distribution then costs nothing.

The statistics are per LEG -- length, climb, turn -- because that is what a
course is to a drone that only ever sees the next two gates. Every one of them
was measured on the 16 gate-to-gate legs of the MegaSaM consensus (scale is
good to +/-2%), and the model below adds exactly two things the marginals do
not say, both of them measured too:

* **turns are correlated, not a random walk.** A free walk with the measured
  37.7 deg turn spread wanders 150 deg over 16 legs and folds the course back
  through itself; the real heading sequence is stationary about the pad-to-gate-1
  axis with a lag-1 autocorrelation of 0.53. That is an AR(1) process, and it is
  what keeps a sampled course pointing down the hangar.
* **length and climb are independent.** Their measured correlation is 0.106 over
  16 legs, i.e. nothing. Sampling grade instead of climb would impose the
  opposite (climb proportional to length) and inflate the climb spread by 24%.

Split out of the event term that uses it, exactly as
:mod:`drone_racer.utils.gate_perturbation` is, so the geometry is testable
without an Isaac runtime. Draws come from the global torch RNG -- seed with
``torch.manual_seed`` for a reproducible course set, as the training scripts
already do for everything else.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LegStats:
    """What eleven laps say a leg of this course looks like.

    Lengths and climbs are clipped to the measured envelope, so a sampled
    course never contains a leg longer, shorter, steeper or more sharply turned
    than anything the pilots actually flew.

    Attributes:
        num_gates: Gates on the course. There is one leg from the launch pad to
            gate 1 plus ``num_gates - 1`` gate-to-gate legs.
        first_gate_pos: Gate 1 relative to the launch pad, which sits at the
            environment origin. Fixed rather than sampled: it is the race start,
            the drone spawns on the pad facing it, and its bearing is the axis
            the rest of the course meanders about.
        length_mean, length_std, length_min, length_max: 3-D leg length (m).
        climb_mean, climb_std, climb_min, climb_max: signed height gained (m).
        grade_min_deg, grade_max_deg: leg inclination envelope. Also what makes
            ``|climb| < length``, hence the horizontal component real.
        turn_std_deg: spread of the signed heading change between consecutive
            legs. Measured 37.7 deg with a mean of 0.2 and 8 left / 8 right --
            a zero-mean Gaussian, whose half-normal quantiles reproduce the
            measured |turn| deciles (4 / 15 / 24 / 42 / 63 deg) to ~1 deg.
        turn_max_deg: largest turn flown. Bounds the sampled turn, which is
            what stops a leg doubling back and keeps the gate-yaw bisector
            non-degenerate.
        turn_correlation: lag-1 autocorrelation of the heading sequence.
            Measured 0.53; 0.5 is used because it makes the stationary heading
            spread and the turn spread the same number, and 16 turns cannot
            tell the two apart.
    """

    num_gates: int
    first_gate_pos: tuple[float, float, float]
    length_mean: float
    length_std: float
    length_min: float
    length_max: float
    climb_mean: float
    climb_std: float
    climb_min: float
    climb_max: float
    grade_min_deg: float
    grade_max_deg: float
    turn_std_deg: float
    turn_max_deg: float
    turn_correlation: float


Q2_LEG_STATS = LegStats(
    num_gates=17,
    first_gate_pos=(2.627, 9.205, 2.447),
    length_mean=12.66,
    length_std=5.37,
    length_min=6.33,
    length_max=25.87,
    climb_mean=1.72,
    climb_std=1.71,
    climb_min=-0.53,
    climb_max=5.72,
    grade_min_deg=-2.4,
    grade_max_deg=30.1,
    turn_std_deg=37.7,
    turn_max_deg=80.0,
    turn_correlation=0.5,
)
"""The AI Grand Prix Q2 course as a distribution: 16 legs x 11 laps of it.

Positions are in the same frame and convention as ``tracks/q2_17gate_msam.yaml``
-- environment-local, launch pad at the origin -- so a sampled track can be
written straight into the gate collection that YAML built.
"""


def sample_tracks(stats: LegStats, num_tracks: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample whole courses: one independent track per row.

    Args:
        stats: The measured per-leg distribution to draw from.
        num_tracks: How many independent courses to generate.
        device: Device for the returned tensors.

    Returns:
        ``(positions, orientations)`` of shape ``(num_tracks, num_gates, 3)``
        and ``(num_tracks, num_gates, 4)``. Positions are environment-local with
        the launch pad at the origin; orientations are yaw-only ``(w, x, y, z)``
        quaternions facing along the direction of flight through the gate.
    """
    legs = stats.num_gates - 1

    # Length: lognormal, whose two parameters follow from the measured mean and
    # standard deviation. It fits what was flown better than it has any right
    # to -- its deciles land within 0.5 m of the measured 6.9 / 8.7 / 11.7 /
    # 16.1 / 19.4 m -- because leg length is a positive quantity with a long
    # right tail, which is what a lognormal is.
    log_std = math.sqrt(math.log1p((stats.length_std / stats.length_mean) ** 2))
    log_mean = math.log(stats.length_mean) - 0.5 * log_std * log_std
    length = torch.randn(num_tracks, legs, device=device).mul(log_std).add(log_mean).exp()
    length = length.clamp(stats.length_min, stats.length_max)

    # Climb: independent of length (measured correlation 0.106), clipped first
    # to its own envelope and then to the grade envelope -- the second clip is
    # tighter on short legs, looser on long ones, and is what guarantees
    # |climb| < length so the horizontal component below is real.
    climb = torch.randn(num_tracks, legs, device=device).mul(stats.climb_std).add(stats.climb_mean)
    climb = climb.clamp(stats.climb_min, stats.climb_max)
    climb = climb.clamp(length * math.sin(math.radians(stats.grade_min_deg)),
                        length * math.sin(math.radians(stats.grade_max_deg)))
    horizontal = (length * length - climb * climb).sqrt()

    # Heading: AR(1) about the pad-to-gate-1 axis. Correlation ``rho`` sets how
    # fast the course returns to its axis; the innovation is sized so the
    # stationary spread is ``turn_std / sqrt(2(1 - rho))`` and therefore the
    # step-to-step difference is the measured turn spread.
    rho = stats.turn_correlation
    heading_std = math.radians(stats.turn_std_deg) / math.sqrt(2.0 * (1.0 - rho))
    innovation = heading_std * math.sqrt(1.0 - rho * rho)
    turn_max = math.radians(stats.turn_max_deg)
    deviation = torch.zeros(num_tracks, device=device)
    deviations = [deviation]
    for _ in range(legs):
        proposal = rho * deviation + innovation * torch.randn(num_tracks, device=device)
        deviation = proposal.clamp(deviation - turn_max, deviation + turn_max)
        deviations.append(deviation)
    # Heading of the leg ARRIVING at each gate, so column i is gate i's approach.
    heading = torch.stack(deviations, dim=1) + math.atan2(stats.first_gate_pos[1], stats.first_gate_pos[0])

    step = torch.stack([horizontal * heading[:, 1:].cos(), horizontal * heading[:, 1:].sin(), climb], dim=-1)
    first = torch.tensor(stats.first_gate_pos, device=device).expand(num_tracks, 1, 3)
    positions = torch.cat([first, step], dim=1).cumsum(dim=1)

    # A gate faces the bisector of the legs it joins -- the direction the drone
    # is actually travelling as it passes through -- which is how the yaws in
    # the reconstructed map were inferred in the first place. The last gate has
    # no outgoing leg and faces along its approach. Turns are bounded well below
    # 180 deg, so the two headings never cancel and the bisector is always defined.
    outgoing = torch.cat([heading[:, 1:], heading[:, -1:]], dim=1)
    half_yaw = 0.5 * torch.atan2(heading.sin() + outgoing.sin(), heading.cos() + outgoing.cos())
    zero = torch.zeros_like(half_yaw)
    orientations = torch.stack([half_yaw.cos(), zero, zero, half_yaw.sin()], dim=-1)
    return positions, orientations
