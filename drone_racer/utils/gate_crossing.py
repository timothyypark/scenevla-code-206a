# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Swept gate-plane geometry shared by physical-course scoring and diagnostics."""

import torch


def opening_crossing(
    previous: torch.Tensor,
    current: torch.Tensor,
    half_width: torch.Tensor,
    half_height: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Classify forward crossings at the plane intersection, in gate coordinates.

    A point exactly on the plane is credited on arrival, only once. Aperture
    boundaries are excluded; vehicle/frame contact remains a physics check.
    """
    delta = current - previous
    denominator = torch.where(delta[..., 0] != 0, delta[..., 0], 1.0)
    fraction = -previous[..., 0] / denominator
    intersection = previous + fraction.unsqueeze(-1) * delta
    crossed = (previous[..., 0] < 0) & (current[..., 0] >= 0)
    inside = (intersection[..., 1].abs() < half_width) & (
        intersection[..., 2].abs() < half_height
    )
    return crossed, crossed & inside
