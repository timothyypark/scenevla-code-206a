# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""CPU SITL adapter against actual Isaac observations and PhysX gate geometry."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/validation"))
from physical_policy_adapter import PhysicalCourse, PhysicalPolicyAdapter

pytestmark = pytest.mark.skipif(
    os.environ.get("AIGP_ISAAC_TESTS") != "1", reason="requires launched Isaac runtime"
)


def test_cpu_adapter_matches_isaac_and_actual_physx_overlap() -> None:
    from isaaclab.envs import ManagerBasedRLEnv
    from omni.physx import get_physx_scene_query_interface

    from drone_racer.envs.physical_training import PhysicalTrainingEnvCfg
    from drone_racer.mdp.commands import GateTargetingCommand
    from drone_racer.mdp.physical_actions import PhysicalRateAction

    actor = Path(
        os.environ.get(
            "AIGP_PHYSICAL_ACTOR",
            "logs/validation_20260920_090830/eval_collective_hover_initialization_01/actor_normalized.pt",
        )
    )
    assert actor.exists()
    cfg = PhysicalTrainingEnvCfg()
    cfg.seed = 20260922
    cfg.scene.num_envs = 4
    cfg.sim.enable_scene_query_support = True
    env = ManagerBasedRLEnv(cfg=cfg)
    try:
        observations, _ = env.reset()
        command = env.command_manager.get_term("target")
        action = env.action_manager.get_term("control_action")
        assert isinstance(command, GateTargetingCommand)
        assert isinstance(action, PhysicalRateAction)
        course = PhysicalCourse()
        adapter = PhysicalPolicyAdapter(actor, "clean", 20260922)
        gpu_actor = torch.jit.load(str(actor), map_location=env.device).eval()
        states = action.robot.data.root_state_w.cpu().numpy().copy()
        states[:, :3] -= env.scene.env_origins.cpu().numpy()
        policy = observations["policy"]
        assert isinstance(policy, torch.Tensor)
        with torch.inference_mode():
            cpu_inference = adapter.actor(policy.cpu())
            gpu_inference = gpu_actor(policy).cpu()
        torch.testing.assert_close(cpu_inference, gpu_inference, atol=2e-6, rtol=2e-5)
        for index, state in enumerate(states):
            course.index = int(command.next_gate_idx[index])
            corners = course.corners(state[:3])
            actual = (
                torch.cat(
                    [
                        command.target_gate_inner_corners_w[index],
                        command.next_gate_inner_corners_w[index],
                    ],
                    0,
                )
                - env.scene.env_origins[index]
            )
            np.testing.assert_allclose(corners, actual.cpu(), atol=3e-5)
            adapter.reset(state, action.raw_actions[index].cpu().numpy())
            np.testing.assert_allclose(
                adapter.observe(state, corners, 0).numpy()[0],
                policy[index].cpu(),
                atol=8e-5,
                rtol=2e-5,
            )
            rc = adapter.control(state, corners, 0)
            with torch.inference_mode():
                expected = adapter.commands.action_to_rc(
                    adapter.actor(policy[index : index + 1].cpu())
                )[0].tolist()
            assert rc[:4] == expected

        query = get_physx_scene_query_interface()
        origin = env.scene.env_origins[0].cpu().numpy()
        rng = np.random.default_rng(20260922)
        hits = 0
        overlaps: list[str] = []

        def record(hit) -> bool:
            overlaps.append(str(hit.collision))
            return True

        for sample in range(300):
            gate = sample % 11
            local = rng.uniform([-0.7, -1.65, -1.65], [0.7, 1.65, 1.65])
            position = course.centers[gate] + course.rotations[gate] @ local
            rotation = (
                course.rotations[gate]
                @ Rotation.from_euler("xyz", rng.uniform(-0.8, 0.8, 3)).as_matrix()
            )
            overlaps.clear()
            query.overlap_box(
                course.body_half.tolist(),
                (position + origin).tolist(),
                Rotation.from_matrix(rotation).as_quat().tolist(),
                record,
                False,
            )
            observed = any("/Gate_" in name for name in overlaps)
            predicted = course.contact(position, rotation)
            assert observed == predicted, (sample, gate, position, overlaps, predicted)
            hits += observed
        assert 30 < hits < 250, hits
        print(f"PHYSICAL_ADAPTER_PHYSX_OVERLAP_MATCHES=300 hits={hits}", flush=True)

        # The deployment adapter and actual Isaac command manager must count
        # the same two laps, including either stacked opening and the finish.
        course = PhysicalCourse()
        command._gates_passed_count[:] = 0
        command._track_completed[:] = False
        for count in range(20):
            station = count % 10
            opening = 10 if station == 8 and count >= 10 else station
            centre = course.centers[opening]
            normal = course.rotations[opening, :, 0]
            previous, current = centre - normal, centre + normal
            crossing_corners = course.corners(current)
            assert course.advance(previous, current)
            pose = action.robot.data.root_link_pose_w.clone()
            pose[:, :3] = env.scene.env_origins + torch.tensor(
                current, device=env.device, dtype=torch.float32
            )
            action.robot.write_root_pose_to_sim(pose)
            env.scene.update(env.physics_dt)
            command.prev_robot_pos_w = env.scene.env_origins + torch.tensor(
                previous, device=env.device, dtype=torch.float32
            )
            command.next_gate_idx[:] = station
            command._update_command()
            assert (command.gates_passed_count == course.passed).all()
            assert command.gate_passed.all()
            assert not command.track_completed.any() and not course.complete
            # Isaac publishes pre-increment gate poses on the passage step,
            # then refreshes them on the following command update. Deployment
            # must retain this one-policy-frame identity timing as well as
            # matching the eventual integer gate count.
            actual = (
                torch.cat(
                    [
                        command.target_gate_inner_corners_w[0],
                        command.next_gate_inner_corners_w[0],
                    ],
                    0,
                )
                - env.scene.env_origins[0]
            )
            np.testing.assert_allclose(crossing_corners, actual.cpu(), atol=3e-5)
            command._update_command()
            assert not command.gate_passed.any()
            actual = (
                torch.cat(
                    [
                        command.target_gate_inner_corners_w[0],
                        command.next_gate_inner_corners_w[0],
                    ],
                    0,
                )
                - env.scene.env_origins[0]
            )
            np.testing.assert_allclose(course.corners(current), actual.cpu(), atol=3e-5)
        x, y, yaw, width = course.contract["finish_line"]
        normal = np.array([np.cos(yaw), np.sin(yaw), 0])
        tangent = np.array([-np.sin(yaw), np.cos(yaw), 0])
        for offset in [width / 2 + 0.1, 0.0]:
            centre = np.array([x, y, 1.35]) + offset * tangent
            previous, current = centre - normal, centre + normal
            course.advance(previous, current)
            pose[:, :3] = env.scene.env_origins + torch.tensor(
                current, device=env.device, dtype=torch.float32
            )
            action.robot.write_root_pose_to_sim(pose)
            env.scene.update(env.physics_dt)
            command.prev_robot_pos_w = env.scene.env_origins + torch.tensor(
                previous, device=env.device, dtype=torch.float32
            )
            command._update_command()
            assert (command.track_completed == course.complete).all()
            assert course.complete == (offset == 0.0)
        print("PHYSICAL_ADAPTER_SCORING_MATCHES=20_gates_and_finish", flush=True)
    finally:
        env.close()
