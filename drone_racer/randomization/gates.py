# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""The arithmetic behind per-environment gate randomization.

Split out of :func:`drone_racer.randomization.events.randomize_gate_poses` so it can be
tested without an Isaac runtime: the event term's job is to fetch the gate
collection and write poses back, while the interesting part -- how a
reconstruction's two kinds of error are turned into two kinds of perturbation --
is plain tensor work and lives here.

The two are not interchangeable:

* **jitter** is drawn per gate per environment, so it is uncorrelated along the
  course and does not grow with distance from the pad. That matches how the
  eleven reconstructions disagree about SHAPE.
* **scale** is one draw per environment applied to every gate, so it is
  perfectly correlated and displaces the far gates most. That matches how two
  metric anchors disagree about SIZE, and no amount of per-gate jitter can
  imitate it.
"""

from __future__ import annotations

import torch


def perturb_gate_poses(
    nominal_pos: torch.Tensor,
    nominal_quat: torch.Tensor,
    *,
    pos_bounds: tuple[tuple[float, float], ...] = ((0.0, 0.0),) * 3,
    yaw_bounds: tuple[float, float] = (0.0, 0.0),
    scale_bounds: tuple[float, float] = (1.0, 1.0),
    minimum_z: float = -float("inf"),
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perturb a batch of gate poses given in the environment-local frame.

    Args:
        nominal_pos: Gate positions, shape ``(num_envs, num_gates, 3)``,
            measured from the environment origin -- which every Q2 map places
            at the launch pad, so scaling here is a stretch about the pad.
        nominal_quat: Gate orientations ``(num_envs, num_gates, 4)`` as
            ``(w, x, y, z)``.
        pos_bounds: Per-axis ``(low, high)`` uniform bounds on each gate's
            independent position offset, in metres, ordered x/y/z.
        yaw_bounds: ``(low, high)`` uniform bounds on each gate's yaw offset
            about world +z, in radians.
        scale_bounds: ``(low, high)`` uniform bounds on the one course-wide
            scale factor drawn per environment.

    Returns:
        ``(positions, orientations, scale)`` where scale has shape
        ``(num_envs,)`` -- the caller publishes it so anything else expressed
        in nominal map coordinates (the RSI rail) can be stretched to match.
    """
    # Repeated laps and vertically stacked openings belong to one physical
    # station. Draw once per station, retaining opposite passage directions
    # and the physical vertical separation of the stacked frames.
    num_envs, num_gates = nominal_pos.shape[:2]
    device = nominal_pos.device
    dtype = nominal_pos.dtype
    same_station = torch.isclose(
        nominal_pos[:, :, None, :2], nominal_pos[:, None, :, :2], atol=1e-5, rtol=0
    ).all(-1)
    station = same_station.long().argmax(-1)
    base_z = nominal_pos[:, None, :, 2].expand(-1, num_gates, -1)
    base_z = base_z.masked_fill(~same_station, float("inf")).amin(-1)
    scale = torch.empty(num_envs, device=device, dtype=dtype).uniform_(
        *scale_bounds, generator=generator
    )
    positions = nominal_pos * scale[:, None, None]
    positions[..., 2] = base_z * scale[:, None] + nominal_pos[..., 2] - base_z

    bounds = torch.tensor(pos_bounds, device=device, dtype=positions.dtype)
    jitter = torch.rand(
        (num_envs, num_gates, 3), device=device, dtype=dtype, generator=generator
    ).gather(1, station[..., None].expand(-1, -1, 3))
    jitter = bounds[:, 0] + jitter * (bounds[:, 1] - bounds[:, 0])
    jitter[..., 2] = torch.maximum(jitter[..., 2], minimum_z - base_z * scale[:, None])
    positions = positions + jitter

    # Yaw-only rotation, so the delta quaternion is (cos(y/2), 0, 0, sin(y/2))
    # and the product with the nominal collapses to four terms.
    half = 0.5 * torch.empty(
        (num_envs, num_gates), device=device, dtype=dtype
    ).uniform_(*yaw_bounds, generator=generator).gather(1, station)
    dw, dz = torch.cos(half), torch.sin(half)
    w, x, y, z = nominal_quat.unbind(dim=-1)
    orientations = torch.stack(
        [dw * w - dz * z, dw * x - dz * y, dw * y + dz * x, dw * z + dz * w], dim=-1
    )
    return positions, orientations, scale
