# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Physical recorded-profile command boundary, independent of Isaac imports.

This profile is deliberately separate from competition-simulator calibration.
All coordinates use body FLU; MSP has AETR order and reversed yaw stick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PhysicalCommandContract:
    """Recorded rates plus explicit, bounded policy command choices.

    The rate bounds and throttle bounds restrict this training candidate;
    they are not assertions about the aircraft's maximum authority.
    """

    max_rates_rad_s: tuple[float, float, float] = (2.0, 1.0, 2.0)
    throttle_rc: tuple[int, int] = (1100, 1400)
    rc_rate: tuple[float, float, float] = (55, 55, 57)
    super_rate: tuple[float, float, float] = (75, 75, 70)
    throttle_mid: int = 54
    throttle_expo: int = 68
    min_check: int = 1050
    digital_idle: float = 0.055
    firmware_dt_s: float = 0.00025
    setpoint_cutoff_hz: float = 15.0
    throttle_cutoff_hz: float = 10.0
    throttle_boost: float = 0.5
    throttle_boost_cutoff_hz: float = 15.0
    thrust_linearization: float = 0.4  # current export; absent from historical header


class PhysicalCommands:
    """One batched action/RC conversion for simulation and policy evaluation."""

    def __init__(self, contract: PhysicalCommandContract, device: str) -> None:
        self.contract = contract
        self.max_rates = torch.tensor(contract.max_rates_rad_s, device=device)
        self.rate_scale = torch.tensor(contract.rc_rate, device=device) * (
            2 * math.pi / 180
        )
        self.super_rate = torch.tensor(contract.super_rate, device=device) / 100
        # Match the integer lookup constructed by pinned fc/rc.c, including
        # truncation towards zero of its negative intermediate values.
        table = []
        for i in range(12):
            offset = 10 * i - contract.throttle_mid
            side = (
                (100 - contract.throttle_mid) if offset > 0 else contract.throttle_mid
            )
            expo_term = math.trunc(contract.throttle_expo * offset**2 / side**2)
            shaped = 10 * contract.throttle_mid + math.trunc(
                offset * (100 - contract.throttle_expo + expo_term) / 10
            )
            table.append(1000 + shaped)
        self.throttle_table = torch.tensor(table, device=device)

    def action_to_rc(self, actions: torch.Tensor) -> torch.Tensor:
        """Normalized [roll,pitch,yaw,collective] -> integer MSP AETR channels."""
        bounded = actions.clamp(-1, 1)
        desired = bounded[..., :3] * self.max_rates
        sticks = desired / (self.rate_scale + self.super_rate * desired.abs())
        channels = torch.empty_like(actions)
        channels[..., :2] = 1500 + 500 * sticks[..., :2]
        channels[..., 3] = 1500 - 500 * sticks[..., 2]
        low, high = self.contract.throttle_rc
        channels[..., 2] = low + (bounded[..., 3] + 1) * 0.5 * (high - low)
        return channels.round().to(torch.int64)

    def rc_to_raw_setpoint(self, channels: torch.Tensor) -> torch.Tensor:
        """Decode actual integer sticks before firmware RC smoothing.

        Return [roll,pitch,yaw] in rad/s and the shaped throttle in [0,1].
        This recorded profile has zero rate expo and zero deadband.
        """
        sticks = (channels[..., [0, 1, 3]].to(torch.float32) - 1500) / 500
        sticks[..., 2] *= -1
        rates = self.rate_scale * sticks / (1 - self.super_rate * sticks.abs())
        minimum = self.contract.min_check
        throttle = (channels[..., 2].clamp(minimum, 2000) - minimum) * 1000
        throttle = torch.div(throttle, 2000 - minimum, rounding_mode="trunc")
        index = torch.div(throttle, 100, rounding_mode="trunc")
        value = self.throttle_table[index] + torch.div(
            (throttle - index * 100)
            * (self.throttle_table[index + 1] - self.throttle_table[index]),
            100,
            rounding_mode="trunc",
        )
        return torch.cat([rates, ((value - 1000) / 1000).unsqueeze(-1)], dim=-1)


class FirmwarePT3:
    """Exact repeated firmware PT3 updates for a held input over one physics step.

    The closed form equals N updates at the recorded PID period, so a 2 ms
    physics integration does not silently change the RC-filter coefficients.
    State layout is [environment, channel, cascade stage].
    """

    def __init__(
        self,
        num_envs: int,
        physics_dt_s: float,
        contract: PhysicalCommandContract,
        device: str,
    ) -> None:
        steps = round(physics_dt_s / contract.firmware_dt_s)
        assert steps >= 1 and math.isclose(
            steps * contract.firmware_dt_s, physics_dt_s, abs_tol=1e-9
        )
        cutoffs = torch.tensor(
            [contract.setpoint_cutoff_hz] * 3 + [contract.throttle_cutoff_hz],
            device=device,
        )
        correction = 1 / math.sqrt(2 ** (1 / 3) - 1)
        alpha = contract.firmware_dt_s / (
            1 / (2 * math.pi * correction * cutoffs) + contract.firmware_dt_s
        )
        power = (1 - alpha) ** steps
        self.transition = torch.zeros(4, 3, 3, device=device)
        for stage in range(3):
            self.transition[:, stage, stage] = power
        self.transition[:, 1, 0] = self.transition[:, 2, 1] = power * steps * alpha
        self.transition[:, 2, 0] = power * steps * (steps + 1) / 2 * alpha**2
        self.state = torch.zeros(num_envs, 4, 3, device=device)

    def reset(self, env_ids: torch.Tensor, values: torch.Tensor) -> None:
        self.state[env_ids] = values[..., None]

    def step(self, values: torch.Tensor) -> torch.Tensor:
        offset = self.state - values[..., None]
        self.state = values[..., None] + torch.einsum(
            "cij,ncj->nci", self.transition, offset
        )
        return self.state[..., 2]


def rotor_speed_from_command(
    command: torch.Tensor, voltage: torch.Tensor, coefficients: torch.Tensor
) -> torch.Tensor:
    """Frozen loaded-flight static map in canonical FL,FR,RR,RL rotor order."""
    drive = command.clamp(0, 1) * voltage
    a, b = coefficients[:, 0], coefficients[:, 1]
    return 2 * drive / (a + torch.sqrt(a.square() + 4 * b * drive))
