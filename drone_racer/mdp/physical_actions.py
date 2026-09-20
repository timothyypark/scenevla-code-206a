# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Recorded-profile closed-loop surrogate for physical training experiments.

RC smoothing precedes the blackbox setpoint-to-gyro fit. Collective motor lag
is separate; no motor lag is cascaded under the identified rotational loop.
Collective-preserving rotor-force bounds limit the resulting torque. This is a surrogate,
not an implementation of Betaflight PID, RPM filters, or dynamic idle.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from drone_racer.assets.archer_b2 import ARCHER_B2_INERTIA, ARCHER_B2_MASS
from drone_racer.dynamics.physical import (
    FirmwarePT3,
    PhysicalCommandContract,
    PhysicalCommands,
    rotor_speed_from_command,
)
from drone_racer.dynamics.physical_collective import (
    FirmwareCollective,
    collective_motor_fraction,
)
from drone_racer.dynamics.physical_observations import PhysicalStateHistory

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

ROOT = Path(__file__).parents[2]


class PhysicalRateAction(ActionTerm):
    cfg: PhysicalRateActionCfg

    def __init__(self, cfg: PhysicalRateActionCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.robot: RigidObject = env.scene[cfg.asset_name]
        self.contract = PhysicalCommandContract()
        self.commands = PhysicalCommands(self.contract, self.device)
        self.filter = FirmwarePT3(
            self.num_envs, env.physics_dt, self.contract, self.device
        )
        self.collective_filter = FirmwareCollective(
            self.num_envs, env.physics_dt, self.contract, self.device
        )
        n, dev = self.num_envs, self.device
        self.rows = torch.arange(n, device=dev)
        self.axes = torch.arange(3, device=dev)
        self.dt = float(env.physics_dt)
        assert abs(self.dt - 0.002) < 1e-9, (
            "this candidate uses a 2 ms integration grid"
        )
        motor = json.loads(Path(cfg.motor_model_path).read_text())
        rates = json.loads(Path(cfg.rate_model_path).read_text())
        self.coefficients = torch.tensor(motor["coefficients_a_b"], device=dev)[
            [3, 1, 0, 2]
        ]
        models = [rates["pooled_axes"], *rates["paired_episode_models"].values()]
        self.rate_models = torch.tensor(
            [
                [[axis["tau_s"], axis["delay_s"], axis["gain"]] for axis in model]
                for model in models
            ],
            device=dev,
        )
        self.motor_models = torch.tensor(
            [[0.006, 0.011], [motor["tau_up_s"], motor["tau_down_s"]]], device=dev
        )
        self.inertia = torch.tensor(ARCHER_B2_INERTIA, device=dev)
        self.mass = ARCHER_B2_MASS
        self.weight = self.mass * 9.80665
        self._raw_actions = torch.zeros(n, 4, device=dev)
        self._processed_actions = torch.zeros(n, 4, device=dev)
        self.commanded_rc = torch.full((n, 4), 1500, dtype=torch.int64, device=dev)
        self.raw_setpoint = torch.zeros(n, 4, device=dev)
        self.voltage = torch.full((n, 1), 22.0, device=dev)
        self.kf = torch.full((n, 1), 7.611e-6, device=dev)
        self.drag = torch.full((n, 1), 0.315, device=dev)
        self.motor_tau = self.motor_models[0].expand(n, 2).clone()
        self.rate_tau = self.rate_models[0, :, 0].expand(n, 3).clone()
        self.rate_gain = self.rate_models[0, :, 2].expand(n, 3).clone()
        self.rate_delay = (
            (self.rate_models[0, :, 1] / self.dt).round().long().expand(n, 3).clone()
        )
        self.transport_delay = torch.zeros(n, dtype=torch.long, device=dev)
        self.input_history = torch.zeros(n, 11, 4, device=dev)
        self.rate_history = torch.zeros(n, 6, 3, device=dev)
        self.input_index = self.rate_index = 0
        self.rotor_speed = torch.zeros(n, 4, device=dev)
        self.wind_world = torch.zeros(n, 3, device=dev)
        self.state_history = PhysicalStateHistory(n, self.dt, dev)
        self.force = torch.zeros(n, 1, 3, device=dev)
        self.torque = torch.zeros_like(self.force)
        # Canonical FL,FR,RR,RL; bench rectangle, source torque prior.
        self.allocation = torch.tensor(
            [
                [1, 1, 1, 1],
                [0.07065, -0.07065, -0.07065, 0.07065],
                [-0.1095, -0.1095, 0.1095, 0.1095],
                [0.015, -0.015, 0.015, -0.015],
            ],
            device=dev,
        )
        self.allocation_inverse = torch.linalg.inv(self.allocation)
        self.wrench_saturation = torch.zeros(n, dtype=torch.bool, device=dev)
        self.reset(self.rows)

    @property
    def action_dim(self) -> int:
        return 4

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """Actual quantized pre-smoothing [rates rad/s, shaped collective 0..1]."""
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions.clamp(-1, 1)
        self.commanded_rc[:] = self.commands.action_to_rc(self._raw_actions)
        self.raw_setpoint[:] = self.commands.rc_to_raw_setpoint(self.commanded_rc)
        self._processed_actions[:] = self.raw_setpoint

    def apply_actions(self) -> None:
        self.state_history.record(self.robot.data.root_state_w)
        self.input_history[:, self.input_index] = self.raw_setpoint
        delayed = self.input_history[
            self.rows, (self.input_index - self.transport_delay) % 11
        ]
        self.input_index = (self.input_index + 1) % 11
        smoothed = self.filter.step(delayed)
        self.rate_history[:, self.rate_index] = smoothed[:, :3]
        reference = self.rate_history[
            self.rows[:, None], (self.rate_index - self.rate_delay) % 6, self.axes
        ]
        self.rate_index = (self.rate_index + 1) % 6
        rate = self.robot.data.root_ang_vel_b
        alpha = -torch.expm1(-self.dt / self.rate_tau)
        acceleration = alpha * (self.rate_gain * reference - rate) / self.dt
        moment = self.inertia * acceleration + torch.linalg.cross(
            rate, self.inertia * rate
        )
        command = self.contract.digital_idle + (
            1 - self.contract.digital_idle
        ) * self.collective_filter.step(delayed[:, 3:4])
        target = rotor_speed_from_command(command, self.voltage, self.coefficients)
        tau = torch.where(
            target >= self.rotor_speed, self.motor_tau[:, :1], self.motor_tau[:, 1:]
        )
        self.rotor_speed += -torch.expm1(-self.dt / tau) * (target - self.rotor_speed)
        collective = (self.kf * self.rotor_speed.square()).sum(-1, keepdim=True)
        requested = torch.cat([collective, moment], dim=-1)
        rotor_force = requested @ self.allocation_inverse.T
        cap = (
            self.kf
            * rotor_speed_from_command(
                torch.full_like(self.voltage, 0.52876), self.voltage, self.coefficients
            ).square()
        )
        # Independent clipping of negative rotor forces creates collective lift
        # from a zero-sum torque request. Preserve collective and scale the
        # differential instead. This conservative steady-force projection does
        # not model Betaflight mixer / rotor-inertia coupling; SITL comparisons
        # quantify that remaining discrepancy separately.
        base = (collective / 4).minimum(cap.amin(-1, keepdim=True))
        differential = rotor_force - collective / 4
        available = torch.where(differential >= 0, cap - base, base)
        scale = (
            (available / differential.abs().clamp_min(1e-12))
            .amin(-1, keepdim=True)
            .clamp(0, 1)
        )
        limited = base + scale * differential
        self.wrench_saturation[:] = (limited - rotor_force).abs().amax(-1) > 1e-5
        realized = limited @ self.allocation.T
        self.force.zero_()
        self.force[:, 0, 2] = realized[:, 0]
        wind_body = math_utils.quat_apply_inverse(
            self.robot.data.root_quat_w, self.wind_world
        )
        air_velocity = self.robot.data.root_lin_vel_b - wind_body
        self.force[:, 0, :2] -= self.mass * self.drag * air_velocity[:, :2]
        self.torque[:, 0] = realized[:, 1:]
        self.robot.set_external_force_and_torque(self.force, self.torque)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        ids = (
            self.rows
            if env_ids is None
            else torch.as_tensor(env_ids, device=self.device)
        )
        count = len(ids)
        if self.cfg.domain_randomization:
            chosen = torch.randint(
                1, len(self.rate_models), (count,), device=self.device
            )
            motors = torch.randint(0, 2, (count,), device=self.device)
            self.voltage[ids] = torch.empty(count, 1, device=self.device).uniform_(
                22, 25
            )
            self.kf[ids] = torch.empty(count, 1, device=self.device).uniform_(
                7.5e-6, 7.7e-6
            )
            self.drag[ids] = torch.empty(count, 1, device=self.device).uniform_(
                0.30, 0.33
            )
            self.transport_delay[ids] = torch.randint(
                0, 11, (count,), device=self.device
            )
        else:
            chosen = motors = torch.zeros(count, dtype=torch.long, device=self.device)
        self.rate_tau[ids] = self.rate_models[chosen, :, 0]
        self.rate_delay[ids] = (self.rate_models[chosen, :, 1] / self.dt).round().long()
        self.rate_gain[ids] = self.rate_models[chosen, :, 2]
        self.motor_tau[ids] = self.motor_models[motors]
        low = torch.full((count,), 1100, device=self.device, dtype=torch.int64)
        high = torch.full_like(low, 1400)
        rc = torch.full((count, 4), 1500, device=self.device, dtype=torch.int64)
        for _ in range(9):
            rc[:, 2] = (low + high) // 2
            shaped = self.commands.rc_to_raw_setpoint(rc)[:, 3:4]
            digital = self.contract.digital_idle + (
                1 - self.contract.digital_idle
            ) * collective_motor_fraction(shaped, self.contract.thrust_linearization)
            speed = rotor_speed_from_command(
                digital, self.voltage[ids], self.coefficients
            )
            below = (self.kf[ids] * speed.square()).sum(-1) < self.weight
            low = torch.where(below, rc[:, 2] + 1, low)
            high = torch.where(below, high, rc[:, 2])
        rc[:, 2] = high
        raw = self.commands.rc_to_raw_setpoint(rc)
        self.commanded_rc[ids] = rc
        self.raw_setpoint[ids] = self._processed_actions[ids] = raw
        self._raw_actions[ids] = 0
        self._raw_actions[ids, 3] = 2 * (high - 1100) / 300 - 1
        self.filter.reset(ids, raw)
        self.collective_filter.reset(ids, raw[:, 3:4])
        self.input_history[ids] = raw[:, None]
        self.rate_history[ids] = 0
        self.rotor_speed[ids] = rotor_speed_from_command(
            self.contract.digital_idle
            + (1 - self.contract.digital_idle)
            * collective_motor_fraction(
                raw[:, 3:4], self.contract.thrust_linearization
            ),
            self.voltage[ids],
            self.coefficients,
        )
        self.wind_world[ids] = 0
        self.state_history.pending_reset[ids] = True
        self.wrench_saturation[ids] = False
        # Isaac's implementation accepts tensor indices; its public annotation
        # currently lists only Sequence[int]. Keep these indices on the GPU.
        self.robot.reset(cast(Sequence[int], ids))


@configclass
class PhysicalRateActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = PhysicalRateAction
    asset_name: str = "robot"
    motor_model_path: str = str(
        ROOT / "docs/validation_20260920/motor_response_candidate.json"
    )
    rate_model_path: str = str(
        ROOT / "docs/validation_20260920/closed_rate_candidate.json"
    )
    domain_randomization: bool = False
