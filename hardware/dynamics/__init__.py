# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""The quadrotor plant — pure batched-torch functions, one implementation.

This is the single home of the physics math used by
:class:`drone_racer.mdp.ctbr_actions.RateControlAction` (the 106B plant) and
the unit tests. Every function is pure: tensors in, tensors out, no state.
When system-id's ``plant.yaml`` lands, its numbers flow through
``RateControlActionCfg`` into these functions — nothing here hardcodes a
vehicle.

Frames and conventions: X-configuration quadrotor; wrench order
``[T, tau_x, tau_y, tau_z]``; per-rotor thrusts ``(N, 4)``.
"""

from __future__ import annotations

import math

import torch


def x_allocation_matrix(arm_length: float, km_over_kf: float, device) -> torch.Tensor:
    """(4, 4) X-configuration allocation: ``[T, tau] = A @ f_rotors``.

    ``arm_length`` is the centre-to-motor distance; the per-axis moment arm is
    ``arm_length / sqrt(2)``. ``km_over_kf`` is the reactive yaw-torque to
    thrust ratio per rotor.
    """
    d = arm_length / math.sqrt(2.0)
    k = km_over_kf
    return torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [d, -d, -d, d],
            [-d, -d, d, d],
            [k, -k, k, -k],
        ],
        device=device,
    )


def rate_loop_torque(
    body_rate: torch.Tensor,
    rate_ref: torch.Tensor,
    gain: torch.Tensor,
    inertia_diag: torch.Tensor,
    acc_caps: torch.Tensor,
    torque_scale: torch.Tensor,
) -> torch.Tensor:
    """P rate loop: desired angular acceleration -> body torque ``(N, 3)``.

    ``acc_des = -(body_rate - rate_ref) * gain`` clamped per-axis to
    ``acc_caps`` (prioritized desaturation), then ``tau = I * acc * scale``
    (``torque_scale`` carries the inertia-DR equivalent 1/s factor).
    """
    acc_des = -(body_rate - rate_ref) * gain
    acc_des = acc_des.clamp(-acc_caps, acc_caps)
    return inertia_diag * acc_des * torque_scale


def rotor_lag_step(
    thrusts: torch.Tensor,
    thrusts_cmd: torch.Tensor,
    alpha_up: torch.Tensor,
    alpha_down: torch.Tensor,
) -> torch.Tensor:
    """First-order rotor lag: one physics-step blend toward the command.

    Separate spool-up / spool-down blend factors (106B ``tau_up``/``tau_down``
    alphas, already converted to the caller's physics dt).
    """
    delta = thrusts_cmd - thrusts
    alpha = torch.where(delta >= 0, alpha_up, alpha_down)
    return thrusts + alpha * delta


def airspeed_thrust_blend(
    thrusts: torch.Tensor,
    v_lat: torch.Tensor,
    airspeed_tw_quarter_weight: torch.Tensor,
    vref: float,
    wmax: float,
) -> torch.Tensor:
    """Translational-lift pinning: blend the collective toward the airspeed
    thrust as lateral airspeed grows; per-rotor differentials about the mean
    are preserved (see the 106B multirotor model for rationale).
    """
    w = wmax * (v_lat / vref).clamp(0.0, 1.0)
    return (thrusts + w * (airspeed_tw_quarter_weight - thrusts.mean(-1, keepdim=True))).clamp_min(0.0)


def quadratic_drag_w(lin_vel_w: torch.Tensor, drag_coef: torch.Tensor, mass: float) -> torch.Tensor:
    """Quadratic body drag opposing velocity, world frame: ``F = -k m |v| v``."""
    airspeed = lin_vel_w.norm(dim=-1, keepdim=True)
    return -(drag_coef * mass) * airspeed * lin_vel_w
