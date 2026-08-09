# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Collective-thrust + body-rate (CTBR) action term, ported from the 106B stack.

This is the action interface the successful 106B/AI-Grand-Prix Q1 PPO policy
was trained against (OmniDrones ``RateController``): the policy outputs
``[rate_x, rate_y, rate_z, thrust]`` in ``[-1, 1]`` and an inner first-order
rate loop converts that to rotor thrusts.

Pipeline (per control step)::

    raw action (4,) in [-1, 1]
      → per-channel transport latency plus per-env jitter
      → rates: a[:3] * max_body_rates      thrust: (a[3]+1)/2 * max_total_thrust
      → acc_des = -(body_rate - rate_ref) * pole * gain_scale   (per-axis)
      → acc_des clamped to rate_acc_caps (prioritized desaturation)
      → torque = I_diag * acc_des
      → inverse allocation → per-rotor thrusts, clamped to [0, f_max]
      → (per physics step) first-order rotor lag, airspeed-thrust pinning,
        quadratic body drag → net force/torque on the body

Domain randomization (matching ``cfg/task/DroneRaceQ1.yaml`` of the 106B
project, resampled every episode via :func:`randomize_ctbr_dynamics`):

* ``drag_coef_scale``      — quadratic body-drag coefficient
* ``t2w_scale``            — rotor thrust authority (KF / thrust-to-weight)
* ``inertia_scale``        — applied as an inverse torque scale (equivalent
                             effect on the rotational closed loop)
* ``tau_up`` / ``tau_down``— rotor first-order blend factor per physics step
* ``airspeed_thrust_tw``   — T/W the thrust converges to at speed
* ``rate_gain_scale``      — per-axis log-uniform scale on the rate-loop gain
* ``action_latency``       — identified per-channel delay with integer jitter
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from drone_racer.assets.seven_in_physics import (
    SEVEN_IN_ARM_LENGTH,
    SEVEN_IN_DRAG_COEF,
    SEVEN_IN_SIM_MASS,
    SEVEN_IN_THRUST_COEF,
    SEVEN_IN_URDF_IXX,
    SEVEN_IN_URDF_IYY,
    SEVEN_IN_URDF_IZZ,
)
from drone_racer.dynamics import (
    airspeed_thrust_blend,
    quadratic_drag_w,
    rate_loop_torque,
    rotor_lag_step,
    x_allocation_matrix,
)
from drone_racer.utils.logger import log

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class RateControlAction(ActionTerm):
    """CTBR action term with 106B-ported inner rate loop and domain randomization."""

    cfg: RateControlActionCfg

    def __init__(self, cfg: RateControlActionCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.cfg = cfg

        self._robot: Articulation = env.scene[self.cfg.asset_name]
        self._body_id = self._robot.find_bodies("body")[0]

        n = self.num_envs
        dev = self.device

        self._raw_actions = torch.zeros(n, 4, device=dev)
        self._processed_actions = torch.zeros(n, 4, device=dev)
        self._thrust = torch.zeros(n, 1, 3, device=dev)
        self._moment = torch.zeros(n, 1, 3, device=dev)

        # --- nominal plant/controller parameters -----------------------------
        self._mass = float(cfg.mass)
        self._weight = self._mass * 9.81
        self._inertia_diag = torch.tensor(cfg.inertia_diag, device=dev)
        self._rate_poles = torch.tensor(cfg.rate_poles, device=dev)
        self._acc_caps = torch.tensor(cfg.rate_acc_caps, device=dev)
        self._max_body_rates = torch.tensor(cfg.max_body_rates, device=dev)
        self._max_total_thrust_0 = float(cfg.thrust_to_weight_max) * self._weight
        # (c2, c1, c0) of T/W over the normalized collective. Default is the
        # linear Iris map, so an unset curve reproduces the ported Q1 plant bit
        # for bit; thrust_to_weight_max stays the rotor SATURATION cap.
        self._thrust_curve = cfg.thrust_curve or (
            0.0,
            float(cfg.thrust_to_weight_max),
            0.0,
        )
        c2, c1, c0 = self._thrust_curve
        if abs(c2) < 1e-9:
            hover_u = (1.0 - c0) / c1
        else:
            discriminant = c1 * c1 - 4.0 * c2 * (c0 - 1.0)
            assert discriminant >= 0.0
            hover_u = (-c1 + math.sqrt(discriminant)) / (2.0 * c2)
        assert 0.0 <= hover_u <= 1.0
        self._hover_raw_action = torch.tensor(
            [0.0, 0.0, 0.0, 2.0 * hover_u - 1.0], device=dev
        )
        self._f_rotor_max_0 = self._max_total_thrust_0 / 4.0

        # X-configuration allocation: [T, tau_x, tau_y, tau_z] = A @ f_rotors.
        self._alloc = x_allocation_matrix(
            cfg.arm_length, cfg.yaw_torque_coef / cfg.thrust_coef, dev
        )
        self._alloc_inv = torch.linalg.inv(self._alloc)

        # --- per-env randomized parameters (nominal defaults) ----------------
        self._gain_scale = torch.ones(n, 3, device=dev)
        self._torque_scale = torch.ones(n, 1, device=dev)  # 1 / inertia_scale
        # Per-rotor realized thrust gain (106B randomizes KF PER ROTOR while
        # the controller normalizes by nominal max thrust, so demanded thrust
        # is delivered scaled by s_r even below saturation — a multiplicative
        # actuator-gain error plus a persistent torque bias the rate loop
        # must reject). The saturation cap scales with the same factor.
        self._thrust_scale = torch.ones(n, 4, device=dev)  # per-rotor t2w gain
        self._drag_coef = torch.full((n, 1), float(cfg.drag_coef), device=dev)
        self._airspeed_tw = torch.full(
            (n, 1), float(cfg.airspeed_thrust_tw), device=dev
        )
        tau_mid = 0.5 * (cfg.dr_tau_up[0] + cfg.dr_tau_up[1]) if cfg.dr_tau_up else 1.0
        self._alpha_up = torch.full((n, 1), float(tau_mid), device=dev)
        self._alpha_down = torch.full((n, 1), float(tau_mid), device=dev)

        # The designed excitation identifies different transport delays by
        # axis. Keep those delays separate; a single slow pole cannot represent
        # a fast inner loop behind a held-command/transport delay.
        jitter_hi = (
            cfg.dr_action_latency_jitter[1] if cfg.dr_action_latency_jitter else 0
        )
        self._max_latency = max(cfg.action_latency_steps) + jitter_hi
        self._delay_steps = (
            torch.tensor(cfg.action_latency_steps, dtype=torch.long, device=dev)
            .expand(n, 4)
            .clone()
        )
        if self._max_latency > 0:
            self._action_history = torch.zeros(n, self._max_latency, 4, device=dev)
            self._action_history[:] = self._hover_raw_action

        # Rotor state for the first-order lag (per-rotor commanded thrust).
        hover_f = self._weight / 4.0
        self._rotor_thrusts = torch.full((n, 4), hover_f, device=dev)
        self._rotor_thrusts_cmd = torch.full((n, 4), hover_f, device=dev)

    # ------------------------------------------------------------------ props
    @property
    def action_dim(self) -> int:
        """CTBR action dimension: 3 body rates + 1 collective thrust."""
        return 4

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """``[rate_ref_x, rate_ref_y, rate_ref_z, thrust_cmd]`` in SI units."""
        return self._processed_actions

    @property
    def has_debug_vis_implementation(self) -> bool:
        return False

    # -------------------------------------------------------------- randomize
    def resample_randomization(self, env_ids: torch.Tensor) -> None:
        """Resample all per-env DR parameters for the given envs (episode reset)."""
        cfg = self.cfg
        n = len(env_ids)
        dev = self.device

        def _uniform(lo: float, hi: float) -> torch.Tensor:
            return torch.empty(n, 1, device=dev).uniform_(lo, hi)

        if cfg.dr_drag_coef_scale and cfg.drag_coef > 0.0:
            self._drag_coef[env_ids] = cfg.drag_coef * _uniform(*cfg.dr_drag_coef_scale)
        if cfg.dr_t2w_scale:
            lo_t, hi_t = cfg.dr_t2w_scale
            self._thrust_scale[env_ids] = torch.empty(n, 4, device=dev).uniform_(
                lo_t, hi_t
            )
        if cfg.dr_inertia_scale:
            # Randomizing the plant inertia by s is equivalent (for the rigid
            # rotational dynamics) to scaling the applied torque by 1/s.
            self._torque_scale[env_ids] = 1.0 / _uniform(*cfg.dr_inertia_scale)
        # 106B tau ranges are alphas PER 2 ms PHYSICS STEP; convert to this
        # sim's physics dt so the covered time constants stay identical:
        # alpha' = 1 - (1 - alpha)^(dt / 0.002).
        alpha_exp = float(self._env.physics_dt) / 0.002
        if cfg.dr_tau_up:
            a = _uniform(*cfg.dr_tau_up)
            self._alpha_up[env_ids] = 1.0 - (1.0 - a) ** alpha_exp
        if cfg.dr_tau_down:
            a = _uniform(*cfg.dr_tau_down)
            self._alpha_down[env_ids] = 1.0 - (1.0 - a) ** alpha_exp
        if cfg.dr_airspeed_thrust_tw:
            self._airspeed_tw[env_ids] = _uniform(*cfg.dr_airspeed_thrust_tw)
        if cfg.dr_rate_gain_scale:
            # Per-axis log-uniform scale, matching the 106B controller DR.
            rng = torch.tensor(cfg.dr_rate_gain_scale, device=dev)  # (3, 2)
            lo, hi = rng[:, 0].log(), rng[:, 1].log()
            u = torch.rand(n, 3, device=dev)
            self._gain_scale[env_ids] = torch.exp(lo + u * (hi - lo))
        if cfg.dr_action_latency_jitter:
            lo_d, hi_d = cfg.dr_action_latency_jitter
            jitter = torch.randint(lo_d, hi_d + 1, (n, 1), device=dev)
            nominal = torch.tensor(cfg.action_latency_steps, device=dev)
            self._delay_steps[env_ids] = (nominal + jitter).clamp_min(0)

    # ---------------------------------------------------------------- process
    def process_actions(self, actions: torch.Tensor) -> None:
        """Convert raw policy actions to rate/thrust references (per control step)."""
        self._raw_actions[:] = actions
        clipped = actions.clamp(-1.0, 1.0)
        smooth = torch.tanh(actions)
        blend = float(self.cfg.action_squash_blend)
        act = clipped.lerp(smooth, blend)

        # Per-env action latency (in control steps), matching the 106B env.
        if self._max_latency > 0:
            env_index = torch.arange(self.num_envs, device=self.device).view(-1, 1)
            channel_index = torch.arange(4, device=self.device).view(1, -1)
            delayed = torch.where(
                self._delay_steps > 0,
                self._action_history[
                    env_index,
                    (self._delay_steps - 1).clamp(min=0),
                    channel_index,
                ],
                act,
            )
            self._action_history = torch.roll(self._action_history, 1, dims=1)
            self._action_history[:, 0] = act
            act = delayed

        self._processed_actions = self._commands_from_squashed(act)

        log(self._env, ["a1", "a2", "a3", "a4"], self._raw_actions)
        log(self._env, ["wx_ref", "wy_ref", "wz_ref", "T_ref"], self._processed_actions)

    def _commands_from_squashed(self, actions: torch.Tensor) -> torch.Tensor:
        """Map post-squash policy actions to physical CTBR commands."""
        # Same scaled→raw mapping as OmniDrones RateController.scaled_to_raw.
        rate_ref = actions[:, :3] * self._max_body_rates
        # Collective through the airframe's thrust curve: T/W = c2*u^2+c1*u+c0
        # over the normalized stick u. Iris is linear (c2=0, c1=t2w_max), the
        # AIGP airframe is measurably quadratic — see thrust_curve on the cfg.
        u = ((actions[:, 3:4] + 1.0) / 2.0).clamp(0.0, 1.0)
        c2, c1, c0 = self._thrust_curve
        thrust_cmd = (c2 * u * u + c1 * u + c0).clamp_min(0.0) * self._weight
        return torch.cat([rate_ref, thrust_cmd], dim=-1)

    def seed_competition_state(
        self,
        env_ids: torch.Tensor,
        action_history: torch.Tensor,
        collective_tw: torch.Tensor,
    ) -> None:
        """Restore the hidden CTBR state paired with a competition reset.

        ``action_history`` is newest-first and already post-squash, matching
        the delay queue's internal representation. The logs identify only the
        collective rotor mean, so all four rotors receive that mean; the rate
        loop reconstructs differential thrust on the first physics step.
        """
        n = env_ids.numel()
        assert action_history.ndim == 3
        assert action_history.shape[0] == n and action_history.shape[2] == 4
        assert action_history.shape[1] >= self._max_latency
        assert collective_tw.shape == (n,)
        assert self.cfg.action_squash_blend == 1.0

        newest = action_history[:, 0]
        self._raw_actions[env_ids] = torch.atanh(newest.clamp(-0.999999, 0.999999))
        delayed = newest
        if self._max_latency > 0:
            self._action_history[env_ids] = action_history[:, : self._max_latency]
            row = torch.arange(n, device=self.device).view(-1, 1)
            channel = torch.arange(4, device=self.device).view(1, -1)
            delay = self._delay_steps[env_ids]
            delayed = torch.where(
                delay > 0,
                action_history[row, (delay - 1).clamp(min=0), channel],
                newest,
            )
        self._processed_actions[env_ids] = self._commands_from_squashed(delayed)

        physical_f = collective_tw.view(-1, 1) * self._weight / 4.0
        internal_f = physical_f / self._thrust_scale[env_ids]
        maximum_f = self._f_rotor_max_0 * self._thrust_scale[env_ids]
        internal_f = internal_f.clamp_min(0.0).minimum(maximum_f)
        self._rotor_thrusts[env_ids] = internal_f
        self._rotor_thrusts_cmd[env_ids] = internal_f

    # ------------------------------------------------------------------ apply
    def apply_actions(self) -> None:
        """Close the rate loop, advance rotor lag, apply forces (per physics step).

        The 106B plant re-runs the rate controller every 2 ms substep (the
        action reference is held for the control step, but rate FEEDBACK
        closes at the physics rate) — reproduced here rather than holding a
        rotor-thrust command computed once per control step.
        """
        rate_ref = self._processed_actions[:, :3]
        thrust_cmd = self._processed_actions[:, 3:4]
        body_rate = self._robot.data.root_ang_vel_b
        torque = rate_loop_torque(
            body_rate,
            rate_ref,
            self._rate_poles * self._gain_scale,
            self._inertia_diag,
            self._acc_caps,
            self._torque_scale,
        )

        wrench = torch.cat([thrust_cmd, torque], dim=-1)  # (N, 4)
        f = wrench @ self._alloc_inv.T  # demanded per-rotor thrusts (N, 4)
        f_max = self._f_rotor_max_0 * self._thrust_scale
        self._rotor_thrusts_cmd = f.clamp(torch.zeros_like(f_max), f_max)

        # First-order rotor lag (106B tau_up / tau_down).
        self._rotor_thrusts = rotor_lag_step(
            self._rotor_thrusts,
            self._rotor_thrusts_cmd,
            self._alpha_up,
            self._alpha_down,
        )

        thrusts = self._rotor_thrusts * self._thrust_scale

        quat = self._robot.data.root_quat_w
        lin_vel_w = self._robot.data.root_lin_vel_w

        # Airspeed-dependent thrust (translational lift): blend the collective
        # mean toward tw*W/4 as lateral airspeed grows; per-rotor differentials
        # about the mean are preserved (see 106B multirotor.py for rationale).
        if self.cfg.airspeed_thrust_wmax > 0.0:
            up_w = math_utils.quat_apply(
                quat,
                torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(
                    self.num_envs, 3
                ),
            )
            v_ax = (lin_vel_w * up_w).sum(-1, keepdim=True)
            v_lat = (lin_vel_w - v_ax * up_w).norm(dim=-1, keepdim=True)
            thrusts = airspeed_thrust_blend(
                thrusts,
                v_lat,
                self._airspeed_tw * self._weight / 4.0,
                self.cfg.airspeed_thrust_vref,
                self.cfg.airspeed_thrust_wmax,
            )

        wrench = thrusts @ self._alloc.T  # (N, 4): [T, tau_x, tau_y, tau_z]

        # Quadratic body drag opposing velocity: F = -k * m * |v| * v (world
        # frame), rotated into the body frame for the external-force API.
        force_b = torch.zeros(self.num_envs, 3, device=self.device)
        force_b[:, 2] = wrench[:, 0]
        if (self._drag_coef > 0).any():
            drag_w = quadratic_drag_w(lin_vel_w, self._drag_coef, self._mass)
            force_b += math_utils.quat_apply(math_utils.quat_inv(quat), drag_w)

        self._thrust[:, 0, :] = force_b
        self._moment[:, 0, :] = wrench[:, 1:]
        self._robot.set_external_force_and_torque(
            self._thrust, self._moment, body_ids=self._body_id
        )

    # ------------------------------------------------------------------ reset
    def reset(self, env_ids) -> None:
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = 0.0
        reset_tw = torch.empty(len(env_ids), 1, device=self.device).uniform_(
            *self.cfg.reset_thrust_to_weight_range
        )
        reset_f = reset_tw * self._weight / 4.0
        self._rotor_thrusts[env_ids] = reset_f
        self._rotor_thrusts_cmd[env_ids] = reset_f
        if self._max_latency > 0:
            self._action_history[env_ids] = self._hover_raw_action

        self._robot.reset(env_ids)
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)


@configclass
class RateControlActionCfg(ActionTermCfg):
    """Configuration for :class:`RateControlAction`.

    Defaults reproduce the plant the 106B Q1 policy was trained on
    (``cfg/task/DroneRaceQ1.yaml`` + ``iris.yaml`` closed-loop response),
    mapped onto the seven-inch airframe of this repo.
    """

    class_type: type[ActionTerm] = RateControlAction

    asset_name: str = "robot"

    reset_thrust_to_weight_range: tuple[float, float] = (1.0, 1.0)
    """Realized collective T/W at reset, including launch/brake motor history."""

    # --- plant ---------------------------------------------------------------
    mass: float = SEVEN_IN_SIM_MASS
    """Body mass (kg) used for thrust/drag scaling."""
    inertia_diag: tuple[float, float, float] = (
        SEVEN_IN_URDF_IXX,
        SEVEN_IN_URDF_IYY,
        SEVEN_IN_URDF_IZZ,
    )
    """Diagonal body inertia (kg·m²) used to convert desired angular
    acceleration to torque."""
    arm_length: float = SEVEN_IN_ARM_LENGTH
    thrust_coef: float = SEVEN_IN_THRUST_COEF
    yaw_torque_coef: float = SEVEN_IN_DRAG_COEF
    """Reactive yaw-torque coefficient per rotor (allocation matrix km)."""

    # --- CTBR interface (must match what the ported policy saw) ---------------
    max_body_rates: tuple[float, float, float] = (3.0, 3.0, 3.0)
    """Body-rate command limits (rad/s); iris.yaml max_body_rates."""
    thrust_to_weight_max: float = 1.61
    """Rotor saturation cap, as a multiple of weight. With the default (linear)
    thrust curve this is also the full-stick collective."""
    thrust_curve: tuple[float, float, float] | None = None
    """(c2, c1, c0) giving T/W = c2·u² + c1·u + c0 over the normalized collective
    u ∈ [0, 1]. ``None`` means the linear Iris map (0, thrust_to_weight_max, 0).
    The AIGP airframe is quadratic: identified on 11 racing laps (33k airborne
    samples), a quadratic fits the binned thrust map at R²=0.9997 against 0.981
    for a straight line, and the real drone reaches T/W 3.6 where the linear
    Iris plant caps out well below it."""
    action_squash_blend: float = 0.0
    """Interpolation from the incumbent's hard clamp (0) to deployment tanh (1)."""
    rate_poles: tuple[float, float, float] = (14.961, 11.331, 2.559)
    """Closed-loop rate poles (1/s) = K/I of the training plant
    (rate_gains [0.52, 0.52, 0.25] over the Iris inertia)."""
    rate_acc_caps: tuple[float, float, float] = (25.0, 30.0, 1.4)
    """Per-axis |angular acceleration| clamp (rad/s²) before allocation."""
    # --- aerodynamic model -----------------------------------------------------
    drag_coef: float = 0.045
    """Quadratic body-drag coefficient (1/m), AIGP-matched."""
    airspeed_thrust_tw: float = 1.05
    airspeed_thrust_vref: float = 15.0
    airspeed_thrust_wmax: float = 0.8
    """Airspeed-thrust model (translational lift), identified from AIGP logs."""

    # --- domain randomization ranges (None disables a term) --------------------
    dr_drag_coef_scale: tuple[float, float] | None = (0.7, 1.3)
    dr_t2w_scale: tuple[float, float] | None = (0.85, 1.15)
    dr_inertia_scale: tuple[float, float] | None = (0.8, 1.2)
    dr_tau_up: tuple[float, float] | None = (0.05, 0.3)
    dr_tau_down: tuple[float, float] | None = (0.05, 0.3)
    dr_airspeed_thrust_tw: tuple[float, float] | None = (0.95, 1.15)
    dr_rate_gain_scale: tuple[tuple[float, float], ...] | None = (
        (0.85, 1.15),
        (0.85, 1.15),
        (0.85, 1.15),
    )
    action_latency_steps: tuple[int, int, int, int] = (0, 0, 0, 0)
    """Nominal roll/pitch/yaw/collective delay in policy control steps."""
    dr_action_latency_jitter: tuple[int, int] | None = (0, 4)
    """Episode-constant shared jitter added to all four nominal delays."""
