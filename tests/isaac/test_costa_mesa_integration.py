"""Actual CUDA PhysX -> ordered Costa Mesa crossing -> shared Rohan reward."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("AIGP_ISAAC_TESTS") != "1", reason="requires launched Isaac"
)


def test_costa_mesa_reward_and_seeded_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.utils.math import matrix_from_quat

    from drone_racer.envs.costa_mesa import CostaMesaEnvCfg
    from drone_racer.mdp.commands import GateTargetingCommand
    from drone_racer.mdp.physical_actions import PhysicalRateAction
    from drone_racer.randomization.presets import TEXTURES
    from drone_racer.randomization.scene import randomize_backdrops, scene_state
    from train.rewards import race_reward

    monkeypatch.setenv("AIGP_SCENE_PRESET", "costa-mesa")
    monkeypatch.setenv("AIGP_SCENE_COMPONENTS", "backdrops,materials")
    monkeypatch.setenv("AIGP_SCENE_MANIFEST", str(tmp_path / "scene.json"))
    cfg = CostaMesaEnvCfg()
    cfg.seed = 31
    cfg.scene.num_envs = 2
    env = ManagerBasedRLEnv(cfg=cfg)
    try:
        env.reset()
        assert env.device == "cuda:0"
        command = env.command_manager.get_term("target")
        control = env.action_manager.get_term("control_action")
        assert isinstance(command, GateTargetingCommand)
        assert isinstance(control, PhysicalRateAction)
        assert command.num_gates == 24 and not command.cfg.gate_alternatives
        ids = torch.tensor([0], device=env.device)
        materials = scene_state(env)["backdrops"]
        other_tint = materials[1][0][0].GetInput("scale").Get()
        randomize_backdrops(env, ids, str(TEXTURES))
        assert materials[1][0][0].GetInput("scale").Get() == other_tint
        # Rewinding only this component stream reproduces its actual USD edits.
        generator = scene_state(env)["rng"][("backdrops", 0)]
        saved = generator.getstate()
        randomize_backdrops(env, ids, str(TEXTURES))
        tint = materials[0][0][0].GetInput("scale").Get()
        texture = materials[0][0][0].GetInput("file").Get()
        generator.setstate(saved)
        randomize_backdrops(env, ids, str(TEXTURES))
        assert materials[0][0][0].GetInput("scale").Get() == tint
        assert materials[0][0][0].GetInput("file").Get() == texture
        event_sum = 0.0
        for target_index in range(24):
            center = command.track.data.object_link_pos_w[:, target_index].clone()
            center[:, 2] += 1.35
            quaternion = command.track.data.object_quat_w[:, target_index]
            rotation = matrix_from_quat(quaternion)
            normal = rotation[:, :, 0]
            pose = torch.cat((center - 0.010 * normal, quaternion), -1)
            control.robot.write_root_pose_to_sim(pose)
            control.robot.write_root_velocity_to_sim(
                torch.cat((normal, torch.zeros_like(normal)), -1)
            )
            env.scene.update(env.physics_dt)
            command.next_gate_idx[:] = target_index
            command.prev_robot_pos_w = pose[:, :3].clone()
            command._update_command()
            previous = control.robot.data.root_pos_w.clone()
            action = control.raw_actions.clone()
            _, reward, terminated, truncated, _ = env.step(action)
            assert not terminated.any() and not truncated.any()
            state = control.robot.data.root_state_w
            expected = race_reward(
                previous[0].cpu().numpy(),
                state[0].cpu().numpy(),
                center[0].cpu().numpy(),
                rotation[0].cpu().numpy(),
                True,
                "",
                action[0].cpu().numpy(),
            )
            actual = env.extras["rohan_reward_terms"]
            for name in expected:
                np.testing.assert_allclose(
                    float(actual[name][0]), expected[name], atol=3e-5
                )
            assert float(reward[0]) == pytest.approx(sum(expected.values()), abs=3e-5)
            assert float(actual["gate"][0]) == 4.0
            event_sum += float(actual["gate"][0])
            assert int(command.gates_passed_count[0]) == target_index + 1
        assert event_sum == 96.0 and command.track_completed.all()
        _, _, terminated, _, _ = env.step(action)
        assert terminated.all()
        assert not env.extras["rohan_reward_terms"]["failure"].any()
        assert int(command.gates_passed_count[0]) == 0
    finally:
        env.close()
