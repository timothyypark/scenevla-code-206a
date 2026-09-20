# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Actual manager -> physical commands -> PhysX -> calibrated observations."""

import os
from collections.abc import Sequence
from typing import cast

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("AIGP_ISAAC_TESTS") != "1",
    reason="run via scripts/validation/isaac_pytest.py",
)


def test_physical_training_step_reset_and_measured_response() -> None:
    from isaaclab.envs import ManagerBasedRLEnv

    from drone_racer.envs.physical_training import (
        PhysicalTrainingDREnvCfg,
        PhysicalTrainingEnvCfg,
    )
    from drone_racer.mdp.commands import GateTargetingCommand
    from drone_racer.mdp.physical_actions import PhysicalRateAction

    randomized = os.environ.get("AIGP_PHYSICAL_DR") == "1"
    cfg = PhysicalTrainingDREnvCfg() if randomized else PhysicalTrainingEnvCfg()
    cfg.seed = 20260920
    cfg.scene.num_envs = 4
    cfg.commands.target.gate_lineup_distance = None
    cfg.commands.target.randomise_start = None
    env = ManagerBasedRLEnv(cfg=cfg)
    try:
        observation, _ = env.reset()
        action = env.action_manager.get_term("control_action")
        assert isinstance(action, PhysicalRateAction)
        policy = observation["policy"]
        assert isinstance(policy, torch.Tensor)
        assert policy.shape == (4, 39)
        assert torch.isfinite(policy).all()
        if randomized:
            assert (policy[:, 33:35] > 0).all()
        else:
            assert (policy[:, 33:35] == 0).all()
        assert (policy[:, 9:33].reshape(4, 8, 3)[..., 2].sum(-1) > 0).all()
        np.testing.assert_allclose(
            action.robot.root_physx_view.get_masses().cpu(), 1.625, rtol=1e-6
        )
        initial = action.robot.data.root_pos_w.clone()
        control = action.raw_actions.clone()
        for _ in range(50):
            observation, reward, terminated, truncated, _ = env.step(control)
            policy = observation["policy"]
            assert isinstance(policy, torch.Tensor)
            assert not terminated.any() and not truncated.any()
            assert torch.isfinite(reward).all() and torch.isfinite(policy).all()
            assert not action.wrench_saturation.any()
        assert (
            torch.max(torch.linalg.norm(action.robot.data.root_pos_w - initial, dim=-1))
            < 0.08
        )
        control[0, 0] = control[1, 1] = control[2, 2] = 0.1
        for _ in range(15):
            _, _, terminated, truncated, _ = env.step(control)
            assert not terminated.any() and not truncated.any()
            assert not action.wrench_saturation.any()
        expected = action.processed_actions[:, :3] * action.rate_gain
        np.testing.assert_allclose(
            action.robot.data.root_ang_vel_b.cpu(),
            expected.cpu(),
            atol=0.006,
            rtol=0.015,
        )
        preserved = action.robot.data.root_state_w[1:].clone()
        # RigidObjectCollection requires tensor indices; the env's annotation
        # still lists Sequence[int]. Exercise the actual vectorized reset path.
        env._reset_idx(cast(Sequence[int], torch.tensor([0], device=env.device)))
        observation = env.observation_manager.compute()
        np.testing.assert_allclose(
            action.robot.data.root_state_w[1:].cpu(), preserved.cpu(), atol=1e-6
        )
        assert (
            action.state_history.values[:, 0] == action.robot.data.root_state_w[0]
        ).all()
        policy = observation["policy"]
        assert isinstance(policy, torch.Tensor) and torch.isfinite(policy).all()
        command = env.command_manager.get_term("target")
        assert isinstance(command, GateTargetingCommand)
        assert command.gates_passed_count[0] == 0
    finally:
        env.close()
