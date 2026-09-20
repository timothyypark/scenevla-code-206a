# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Actual USD/PhysX scene and command-scoring tests. Run via isaac_pytest.py."""

import math
import os
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from drone_racer.mdp.commands import GateTargetingCommand

pytestmark = pytest.mark.skipif(
    os.environ.get("AIGP_ISAAC_TESTS") != "1",
    reason="requires launched Isaac runtime; use scripts/validation/isaac_pytest.py",
)


def target(env: "ManagerBasedRLEnv") -> "GateTargetingCommand":
    from drone_racer.mdp.commands import GateTargetingCommand

    command = env.command_manager.get_term("target")
    assert isinstance(command, GateTargetingCommand)
    return command


@pytest.fixture(scope="module")
def course() -> Iterator["ManagerBasedRLEnv"]:
    from isaaclab.envs import ManagerBasedRLEnv

    from drone_racer.envs.physical_handoff import PhysicalCourseGeometryCfg

    cfg = PhysicalCourseGeometryCfg()
    cfg.scene.num_envs = 2
    cfg.scene.env_spacing = 60.0
    cfg.sim.device = "cuda:0"
    cfg.sim.enable_scene_query_support = True
    cfg.commands.target.debug_vis = False
    env = ManagerBasedRLEnv(cfg=cfg)
    env.reset()
    yield env
    env.close()


def put_robot(env: "ManagerBasedRLEnv", positions: torch.Tensor) -> None:
    robot = env.scene["robot"]
    pose = robot.data.root_link_pose_w.clone()
    pose[:, :3] = positions
    pose[:, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
    robot.write_root_pose_to_sim(pose)
    robot.write_root_velocity_to_sim(torch.zeros(env.num_envs, 6, device=env.device))
    env.scene.update(env.physics_dt)


def crossing(
    env: "ManagerBasedRLEnv",
    station: int,
    local_previous: torch.Tensor,
    local_current: torch.Tensor,
) -> None:
    from isaaclab.utils.math import quat_apply

    cmd = target(env)
    centers = cmd._gate_center_w(cmd.track.data.object_link_pos_w[:, station])
    orientation = cmd.track.data.object_quat_w[:, station]
    previous = centers + quat_apply(orientation, local_previous)
    current = centers + quat_apply(orientation, local_current)
    put_robot(env, current)
    cmd.prev_robot_pos_w = previous.clone()
    cmd.next_gate_idx[:] = station
    cmd._update_command()


def test_actual_apertures_are_open_and_frames_collide(
    course: "ManagerBasedRLEnv",
) -> None:
    from isaaclab.utils.math import quat_apply
    from omni.physx import get_physx_scene_query_interface

    cmd = target(course)
    assert cmd.track.num_objects == 11
    assert cmd.num_gates == 10
    assert cmd.cfg.gate_alternatives == ((8, 10),)
    positions = course.scene.env_origins + torch.tensor(
        [-30.0, -30.0, 5.0], device=course.device
    )
    put_robot(course, positions)
    course.sim.step(render=False)
    course.scene.update(course.physics_dt)
    query = get_physx_scene_query_interface()
    for index in range(11):
        center = cmd._gate_center_w(cmd.track.data.object_link_pos_w[0, index])
        quaternion = cmd.track.data.object_quat_w[0, index]
        normal = quat_apply(
            quaternion, torch.tensor([1.0, 0.0, 0.0], device=course.device)
        )
        tangent = quat_apply(
            quaternion, torch.tensor([0.0, 1.0, 0.0], device=course.device)
        )
        aperture = query.raycast_closest(
            (center - normal).tolist(), normal.tolist(), 2.0
        )
        bar = query.raycast_closest(
            (center + 1.05 * tangent - normal).tolist(), normal.tolist(), 2.0
        )
        assert not aperture["hit"], (index, aperture)
        assert bar["hit"], (index, bar)


def test_either_stacked_opening_scores_once_and_gap_does_not(
    course: "ManagerBasedRLEnv",
) -> None:
    cmd = target(course)
    cmd._gates_passed_count[:] = 0
    previous = torch.tensor([[-1.0, 0.0, 0.0], [-1.0, 0.0, 2.7]], device=course.device)
    current = previous.clone()
    current[:, 0] = 1.0
    crossing(course, 8, previous, current)
    assert cmd.gate_passed.all() and not cmd.gate_missed.any()
    assert (cmd.next_gate_idx == 9).all() and (cmd.gates_passed_count == 1).all()
    previous[:, 2] = 1.35
    current[:, 2] = 1.35
    crossing(course, 8, previous, current)
    assert not cmd.gate_passed.any() and cmd.gate_missed.all()
    assert (cmd.gates_passed_count == 1).all()


def test_scoring_uses_segment_intersection_not_endpoint(
    course: "ManagerBasedRLEnv",
) -> None:
    cmd = target(course)
    cmd._gates_passed_count[:] = 0
    previous = torch.tensor([[-1.0, 0.0, 0.0], [-1.0, 1.8, 0.0]], device=course.device)
    current = torch.tensor([[1.0, 0.8, 0.0], [1.0, 0.0, 0.0]], device=course.device)
    crossing(course, 0, previous, current)
    assert cmd.gate_passed.tolist() == [True, False]
    assert cmd.gate_missed.tolist() == [False, True]
    crossing(course, 0, current, previous)
    assert not cmd.gate_passed.any()


def test_two_laps_finish_only_at_timing_line(course: "ManagerBasedRLEnv") -> None:
    cmd = target(course)
    cmd._gates_passed_count[:] = 0
    cmd._track_completed[:] = False
    previous = torch.tensor([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], device=course.device)
    current = previous.clone()
    current[:, 0] = 1.0
    for _lap in range(2):
        for station in range(10):
            crossing(course, station, previous, current)
            assert cmd.gate_passed.all()
            assert not cmd.track_completed.any()
    assert (cmd.gates_passed_count == 20).all()
    x, y, yaw, width = cmd.cfg.finish_line
    normal = torch.tensor([math.cos(yaw), math.sin(yaw), 0.0], device=course.device)
    tangent = torch.tensor([-math.sin(yaw), math.cos(yaw), 0.0], device=course.device)
    centers = course.scene.env_origins + torch.tensor(
        [x, y, 1.35], device=course.device
    )
    centers[1] += (width / 2 + 0.1) * tangent
    put_robot(course, centers + normal)
    cmd.prev_robot_pos_w = centers - normal
    cmd._update_command()
    assert cmd.track_completed.tolist() == [True, False]
    assert (cmd.gates_passed_count == 20).all()
    np.testing.assert_allclose(
        cmd.track.data.object_link_pos_w[0, 10].cpu().numpy()
        - cmd.track.data.object_link_pos_w[0, 8].cpu().numpy(),
        [0, 0, 2.7],
        atol=1e-5,
    )
