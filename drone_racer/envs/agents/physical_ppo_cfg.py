# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Asymmetric PPO baseline for the separate physical 39-D actor contract."""

from isaaclab.utils import configclass

from .rsl_rl_ppo_cfg import Q2RunnerCfg


@configclass
class PhysicalRunnerCfg(Q2RunnerCfg):
    experiment_name = "archer_b2_physical_20260920"
    save_interval = 10
    num_steps_per_env = 128
    max_iterations = 1000

    def __post_init__(self) -> None:
        # Preserve the baseline architecture and optimizer; adapt discounting
        # from 100 to 50 Hz so the effective wall-time horizon is unchanged.
        self.algorithm.gamma = 0.995**2
        self.algorithm.lam = 0.95**2
        self.algorithm.num_mini_batches = 4
