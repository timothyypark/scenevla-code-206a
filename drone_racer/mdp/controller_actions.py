# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""MDP action space definitions for drone racing.

Defines body-rate control actions that map neural network outputs to motor
commands via a motor model and control allocation matrix.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from drone_racer.assets.seven_in_physics import (
    SEVEN_IN_ARM_LENGTH,
    SEVEN_IN_DRAG_COEF,
    SEVEN_IN_INIT_ROTORS,
    SEVEN_IN_THRUST_COEF,
)
from drone_racer.dynamics.allocation import Allocation
from drone_racer.dynamics.motor import Motor
from drone_racer.utils.logger import log

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class ControlAction(ActionTerm):
    """Body-rate control action term for quadrotor drones.

    Maps neural network outputs (4-dimensional, normalized to [-1, 1]) through a
    motor model and control allocation matrix to produce collective thrust and
    body-frame torques applied as external forces to the drone rigid body.

    The action pipeline is::

        raw actions → clamp [-1,1] → map to [0, omega_max] → motor model → allocation → (thrust, torques)
    """

    cfg: ControlActionCfg
    """The configuration of the action term."""

    def __init__(self, cfg: ControlActionCfg, env: ManagerBasedRLEnv) -> None:
        """Initialize the control action term.

        Args:
            cfg: Action term configuration specifying motor and allocation parameters.
            env: The RL environment instance.
        """
        super().__init__(cfg, env)

        self.cfg = cfg

        self._robot: Articulation = env.scene[self.cfg.asset_name]
        self._body_id = self._robot.find_bodies("body")[0]

        self._elapsed_time = torch.zeros(self.num_envs, 1, device=self.device)
        self._raw_actions = torch.zeros(self.num_envs, 4, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, 4, device=self.device)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)

        self._allocation = Allocation(
            num_envs=self.num_envs,
            arm_length=self.cfg.arm_length,
            thrust_coeff=self.cfg.thrust_coef,
            drag_coeff=self.cfg.drag_coef,
            device=self.device,
            dtype=self._raw_actions.dtype,
        )
        self._motor = Motor(
            num_envs=self.num_envs,
            taus=self.cfg.taus,
            init=self.cfg.init,
            max_rate=self.cfg.max_rate,
            min_rate=self.cfg.min_rate,
            dt=env.physics_dt,
            use=self.cfg.use_motor_model,
            device=self.device,
            dtype=self._raw_actions.dtype,
        )

    @property
    def action_dim(self) -> int:
        """The dimension of the action space.

        Returns:
            Number of action components (4: one per motor).
        """
        # TODO: Make explicit — thrust, rates, and attitude modes all yield dim=4
        # for different reasons; consider an enum-based dispatch.
        return self._raw_actions.shape[1]

    @property
    def raw_actions(self) -> torch.Tensor:
        """The raw (unprocessed) actions from the policy. Shape: ``(num_envs, 4)``."""
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """The processed actions after motor model and allocation.

        Returns:
            Tensor of ``[collective_thrust, torque_x, torque_y, torque_z]``
            per environment. Shape: ``(num_envs, 4)``.
        """
        return self._processed_actions

    @property
    def has_debug_vis_implementation(self) -> bool:
        """Whether this action term has a debug visualization implementation."""
        return False

    def process_actions(self, actions: torch.Tensor) -> None:
        """Process raw policy actions into thrust and torque commands.

        Clamps actions to [-1, 1], maps to [0, omega_max], applies the motor
        dynamics model, and computes thrust/torque via the allocation matrix.

        Args:
            actions: Raw actions from the policy. Shape: ``(num_envs, 4)``.
        """
        self._raw_actions[:] = actions
        clamped = self._raw_actions.clamp_(-1.0, 1.0)
        mapped = (clamped + 1.0) / 2.0
        omega_ref = self.cfg.omega_max * mapped
        omega_real = self._motor.compute(omega_ref)
        self._processed_actions = self._allocation.compute(omega_real)

        log(self._env, ["a1", "a2", "a3", "a4"], self._raw_actions)
        log(self._env, ["w1", "w2", "w3", "w4"], omega_real)

    def apply_actions(self) -> None:
        """Apply computed thrust and torques as external forces on the drone body.

        Sets the z-axis thrust and xyz torques on the robot body via the
        Isaac Sim external force/torque API.
        """
        self._thrust[:, 0, 2] = self._processed_actions[:, 0]
        self._moment[:, 0, :] = self._processed_actions[:, 1:]
        self._robot.set_external_force_and_torque(
            self._thrust, self._moment, body_ids=self._body_id
        )

        self._elapsed_time += self._env.physics_dt
        log(self._env, ["time"], self._elapsed_time)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Reset action buffers, motor state, and robot joint state.

        Args:
            env_ids: Environment indices to reset. If ``None`` or all envs,
                resets every environment.
        """
        if env_ids is None:
            env_ids = list(range(self.num_envs))

        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = 0.0
        self._elapsed_time[env_ids] = 0.0

        self._motor.reset(env_ids)
        self._robot.reset(env_ids)
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)


@configclass
class ControlActionCfg(ActionTermCfg):
    """Configuration for :class:`ControlAction`.

    Specifies motor parameters, control allocation coefficients, and rate
    limits for the quadrotor body-rate controller.
    """

    class_type: type[ActionTerm] = ControlAction

    asset_name: str = "robot"
    """Name of the robot asset in the scene."""

    # Defaults match ``assets/seven_in_physics`` and ``_sim.yaml`` ``drone_physics``.
    arm_length: float = SEVEN_IN_ARM_LENGTH
    """Parameter in :class:`dynamics.Allocation` such that ``arm_length/√2`` is
    the horizontal moment arm (m) from COM to each motor — same convention as
    flightstack ``drone_physics.arm_length`` (aligned with ``seven_in`` URDF)."""
    drag_coef: float = SEVEN_IN_DRAG_COEF
    """Reactive (yaw) torque coefficient per rotor in the allocation matrix."""
    thrust_coef: float = SEVEN_IN_THRUST_COEF
    """Rotor thrust constant ``T = thrust_coef * ω²`` (N·s²/rad²), aligned with
    flightstack ``drone_physics.thrust_coef``."""
    omega_max: float = 5000.0
    """Maximum motor angular velocity (rad/s); matches flightstack
    ``drone_physics.omega_max``."""
    taus: tuple[float, float, float, float] = (0.0001, 0.0001, 0.0001, 0.0001)
    """First-order motor time constants (one per rotor)."""
    init: tuple[float, float, float, float] = (
        SEVEN_IN_INIT_ROTORS,
        SEVEN_IN_INIT_ROTORS,
        SEVEN_IN_INIT_ROTORS,
        SEVEN_IN_INIT_ROTORS,
    )
    """Initial motor speeds (rad/s) near hover: ``√(m·g/(4·thrust_coef))`` (see
    ``seven_in_physics.SEVEN_IN_SIM_MASS``)."""
    max_rate: tuple[float, float, float, float] = (50000.0, 50000.0, 50000.0, 50000.0)
    """Maximum motor spin-up rate in rad/s^2."""
    min_rate: tuple[float, float, float, float] = (
        -50000.0,
        -50000.0,
        -50000.0,
        -50000.0,
    )
    """Maximum motor spin-down rate in rad/s^2 (negative)."""
    use_motor_model: bool = False
    """When False, the first-order motor delay is bypassed (ideal actuators)."""
