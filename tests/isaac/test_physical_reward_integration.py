# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Actual PhysX crossing -> command event -> integrated PPO reward timing."""

import math
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("AIGP_ISAAC_TESTS") != "1", reason="requires launched Isaac runtime"
)


def test_two_laps_pay_each_gate_once_without_progress_discontinuity() -> None:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.utils import math as math_utils

    from drone_racer.envs.physical_training import PhysicalTrainingEnvCfg
    from drone_racer.mdp.commands import GateTargetingCommand
    from drone_racer.mdp.physical_actions import PhysicalRateAction

    cfg = PhysicalTrainingEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = 20260920
    env = ManagerBasedRLEnv(cfg=cfg)
    paid = []
    try:
        env.reset()
        command = env.command_manager.get_term("target")
        control = env.action_manager.get_term("control_action")
        assert isinstance(command, GateTargetingCommand)
        assert isinstance(control, PhysicalRateAction)
        action = control.raw_actions.clone()
        command._gates_passed_count[:] = 0
        command._track_completed[:] = False
        for passage in range(20):
            station = passage % 10
            opening = 10 if station == 8 and passage >= 10 else station
            center = command.track.data.object_link_pos_w[:, opening].clone()
            center[:, 2] += 1.35
            quaternion = command.track.data.object_quat_w[:, opening]
            normal = math_utils.quat_apply(
                quaternion, torch.tensor([[1.0, 0.0, 0.0]], device=env.device)
            )
            # Set up a safe opening-centre approach. The subsequent passage
            # is actual 500 Hz PhysX motion, not a synthetic event flag.
            pose = torch.cat([center - 0.010 * normal, quaternion], -1)
            velocity = torch.cat([normal, torch.zeros_like(normal)], -1)
            control.robot.write_root_pose_to_sim(pose)
            control.robot.write_root_velocity_to_sim(velocity)
            env.scene.update(env.physics_dt)
            command.prev_robot_pos_w = pose[:, :3].clone()
            command.next_gate_idx[:] = station
            command._update_command()
            bonuses = []
            for _ in range(3):
                previous = control.robot.data.root_pos_w.clone()
                _, reward, terminated, truncated, _ = env.step(action)
                assert not terminated.any() and not truncated.any()
                terms = {
                    name: values[0] * env.step_dt
                    for name, values in env.reward_manager.get_active_iterable_terms(0)
                }
                displacement = float(
                    torch.linalg.norm(control.robot.data.root_pos_w - previous)
                )
                assert abs(terms["progress"]) <= 2 * displacement + 2e-5
                assert abs(float(reward[0]) - sum(terms.values())) < 2e-5
                bonuses.append(terms["gate"])
            # Isaac computes rewards before updating commands, so a detected
            # passage pays on the following policy step, exactly once.
            assert bonuses == pytest.approx([0.0, 10.0, 0.0], abs=1e-6)
            assert int(command.gates_passed_count[0]) == passage + 1
            assert not command.track_completed.any()
            paid.extend(bonuses)
        assert sum(paid) == pytest.approx(200.0)

        # Two laps alone do not terminate; the separate timing line must be crossed.
        x, y, yaw, _ = command.cfg.finish_line
        normal = torch.tensor([[math.cos(yaw), math.sin(yaw), 0.0]], device=env.device)
        center = env.scene.env_origins + torch.tensor([[x, y, 1.35]], device=env.device)
        quaternion = torch.tensor(
            [[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]], device=env.device
        )
        pose = torch.cat([center - 0.010 * normal, quaternion], -1)
        control.robot.write_root_pose_to_sim(pose)
        control.robot.write_root_velocity_to_sim(
            torch.cat([normal, torch.zeros_like(normal)], -1)
        )
        env.scene.update(env.physics_dt)
        command.prev_robot_pos_w = pose[:, :3].clone()
        command._update_command()
        _, _, terminated, _, _ = env.step(action)
        assert not terminated.any() and command.track_completed.all()
        _, _, terminated, _, _ = env.step(action)
        assert terminated.all()
        assert env.termination_manager.get_term("complete").all()
        assert int(command.gates_passed_count[0]) == 0  # automatic episode reset
        print(
            "PHYSICAL_REWARD_AUDIT=20 passes, 200 event reward, bounded progress, separate finish and reset"
        )
    finally:
        env.close()
