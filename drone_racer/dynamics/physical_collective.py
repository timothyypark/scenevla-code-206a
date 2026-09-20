# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Firmware collective smoothing, throttle boost and zero-moment motor shaping.

Thrust linearization 40 comes from the current exported profile; the historical
blackbox header does not encode it. Boost 5 and its 15 Hz cutoff are recorded.
This reproduces collective at zero PID mix, not the full Betaflight allocator.
"""

import math

import torch

from drone_racer.dynamics.physical import PhysicalCommandContract


def collective_motor_fraction(
    throttle: torch.Tensor, thrust_linearization: float = 0.4
) -> torch.Tensor:
    """Pinned pidCompensateThrustLinearization -> pidApplyThrustLinearization."""
    compensation = thrust_linearization - 0.5 * thrust_linearization**2
    compensated = throttle / (1 + compensation * (1 - throttle).square())
    return compensated * (1 + thrust_linearization * (1 - compensated).square())


class FirmwareCollective:
    """Exact 4 kHz linear filter state followed by firmware's nonlinear shaping.

    State is three 10 Hz PT3 stages and the 15 Hz throttle-boost PT1 stage.
    Raising their transition to eight updates retains every intermediate
    PT3 input seen by the boost filter within one 2 ms physics interval.
    """

    def __init__(
        self,
        num_envs: int,
        physics_dt_s: float,
        contract: PhysicalCommandContract,
        device: str,
    ) -> None:
        count = round(physics_dt_s / contract.firmware_dt_s)
        assert count >= 1 and math.isclose(
            count * contract.firmware_dt_s, physics_dt_s, abs_tol=1e-9
        )
        dt = contract.firmware_dt_s
        correction = 1 / math.sqrt(2 ** (1 / 3) - 1)
        a3 = dt / (1 / (2 * math.pi * correction * contract.throttle_cutoff_hz) + dt)
        a1 = dt / (1 / (2 * math.pi * contract.throttle_boost_cutoff_hz) + dt)
        transition = torch.zeros(4, 4, device=device, dtype=torch.float64)
        for i in range(3):
            transition[i, i] = 1 - a3
            if i:
                transition[i, :i] = a3 * transition[i - 1, :i]
        transition[3, :3] = a1 * transition[2, :3]
        transition[3, 3] = 1 - a1
        self.transition = torch.linalg.matrix_power(transition, count).float()
        self.state = torch.zeros(num_envs, 4, device=device)
        self.boost = contract.throttle_boost
        self.linearization = contract.thrust_linearization

    def reset(self, env_ids: torch.Tensor, throttle: torch.Tensor) -> None:
        self.state[env_ids] = throttle

    def step(self, throttle: torch.Tensor) -> torch.Tensor:
        self.state = throttle + (self.state - throttle) @ self.transition.T
        filtered = self.state[:, 2:3]
        boosted = (filtered + self.boost * (filtered - self.state[:, 3:4])).clamp(0, 1)
        return collective_motor_fraction(boosted, self.linearization)
