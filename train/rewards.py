# Copyright (c) 2025, Kousheek Chakraborty
# Copyright (c) 2026, Rohan Gulati
# SPDX-License-Identifier: BSD-3-Clause

"""Rohan Gulati's v3 reward, explicitly adapted for Costa Mesa.

Source: rohan/dev c181570, track_real_v3.py and mdp/rewards.py (BSD-3-Clause).
Original contribution: Rohan Gulati <rohangulati@berkeley.edu>, 025c703.
See docs/rohan_richik_integration.md for attribution and deliberate differences.
"""

from dataclasses import asdict, dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class RohanCostaMesaReward:
    # Original Isaac weights times its 0.01 s policy interval for discrete terms.
    progress_per_m: float = 0.25
    gate_event: float = 4.0
    failure_event: float = -5.0
    angular_rate_per_s: float = -0.005
    heading_per_s: float = 2.0
    heading_decay_rad: float = 0.5
    push_per_s: float = 3.0
    push_distance_m: float = 2.0
    push_min_speed_m_s: float = 0.5
    alive_per_s: float = -2.5
    action_bounds_per_s: float = -0.1


REWARD = RohanCostaMesaReward()
REWARD_CONTRACT = {
    "name": "rohan_costa_mesa_v1",
    "author": "Rohan Gulati",
    "upstream_commit": "c181570f125307181adc301e7fab35070437771c",
    "upstream_task": "Isaac-Drone-Racer-track-real-v3",
    "upstream_step_dt_s": 0.01,
    "coefficients": asdict(REWARD),
    "adaptations": [
        "Preserve upstream 100 Hz event/progress integrals at other cadences.",
        "Alive cost -2.5/s instead of -1.5/s removes positive stationary heading reward.",
        "Push-through also requires lateral/vertical proximity within 2 m.",
        "Finish and timeout are not failures; failure suppresses positive credit.",
        "Keep existing raw-action saturation cost and ordered swept crossing rules.",
    ],
}
TERM_NAMES = (
    "progress",
    "gate",
    "failure",
    "angular_rate",
    "heading",
    "push_through",
    "alive",
    "action_bounds",
)


def reward_terms(
    previous: torch.Tensor,
    state: torch.Tensor,
    target: torch.Tensor,
    target_rotation: torch.Tensor,
    passed: torch.Tensor,
    missed: torch.Tensor,
    failed: torch.Tensor,
    alive: torch.Tensor,
    action: torch.Tensor,
    step_dt: float,
) -> dict[str, torch.Tensor]:
    """Shared CPU/CUDA terms; state is position, wxyz, world velocity/rate.

    Target inputs describe the target BEFORE advancement. Event terms are
    cadence independent; continuous terms integrate over the actual interval.
    """
    assert step_dt > 0
    cfg = REWARD
    delta = target - state[..., :3]
    distance = delta.norm(dim=-1)
    direction = delta / distance.clamp_min(1e-9).unsqueeze(-1)
    w, x, y, z = state[..., 3:7].unbind(-1)
    forward = torch.stack(
        (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), -1
    )
    angle = torch.acos((forward * direction).sum(-1).clamp(-1, 1))
    local = torch.einsum("...i,...ij->...j", -delta, target_rotation)
    normal_speed = (state[..., 7:10] * target_rotation[..., :, 0]).sum(-1)
    pushing = (
        (local[..., 0] < 0)
        & (local[..., 0] > -cfg.push_distance_m)
        & (local[..., 1:].abs().amax(-1) < cfg.push_distance_m)
        & (normal_speed > cfg.push_min_speed_m_s)
    )
    valid = ~failed
    progress = (previous - target).norm(dim=-1) - distance
    progress = torch.where(failed, progress.clamp_max(0), progress)
    return {
        "progress": cfg.progress_per_m * progress,
        "gate": cfg.gate_event * (passed & valid) - cfg.gate_event * missed,
        "failure": cfg.failure_event * failed,
        "angular_rate": cfg.angular_rate_per_s
        * state[..., 10:13].square().sum(-1)
        * step_dt,
        "heading": cfg.heading_per_s
        * torch.exp(-angle / cfg.heading_decay_rad)
        * (distance > 1e-9)
        * valid
        * step_dt,
        "push_through": cfg.push_per_s * pushing * valid * step_dt,
        "alive": cfg.alive_per_s * alive * step_dt,
        "action_bounds": cfg.action_bounds_per_s
        * (action.abs() - 1).clamp_min(0).square().sum(-1)
        * step_dt,
    }


def race_reward(
    previous: np.ndarray,
    state: np.ndarray,
    target: np.ndarray,
    target_rotation: np.ndarray,
    passed: bool,
    termination: str,
    action: np.ndarray,
    step_dt: float = 0.02,
) -> dict[str, float]:
    """Betaflight adapter, including a missed forward plane-crossing penalty."""
    before = (previous - target) @ target_rotation
    after = (state[:3] - target) @ target_rotation
    missed = bool(before[0] < 0 <= after[0] and not passed)
    failed = termination in {"contact", "floor", "tilt", "flyaway", "stalled"}
    terms = reward_terms(
        torch.as_tensor(previous),
        torch.as_tensor(state),
        torch.as_tensor(target),
        torch.as_tensor(target_rotation),
        torch.tensor(passed),
        torch.tensor(missed),
        torch.tensor(failed),
        torch.tensor(not failed and termination != "complete"),
        torch.as_tensor(action),
        step_dt,
    )
    return {name: float(value) for name, value in terms.items()}
