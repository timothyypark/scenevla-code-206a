# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Actual PhysX mass, inertia, collision extent, free fall and applied torque."""

import os

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("AIGP_ISAAC_TESTS") != "1",
    reason="run with scripts/validation/isaac_pytest.py",
)


def test_measured_body_in_actual_physx() -> None:
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab.utils import configclass
    from omni.physx import get_physx_scene_query_interface

    from hardware.archer_b2 import (
        ARCHER_B2,
        ARCHER_B2_ENVELOPE,
        ARCHER_B2_INERTIA,
        ARCHER_B2_MASS,
    )

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        robot = ARCHER_B2
        ground = AssetBaseCfg(
            prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg()
        )
        contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/body", update_period=0.002
        )

    simulation = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=0.002,
            device="cuda:0",
            gravity=(0.0, 0.0, -9.80665),
            enable_scene_query_support=True,
        )
    )
    scene = InteractiveScene(SceneCfg(num_envs=2, env_spacing=5.0))
    simulation.reset()
    scene.reset()
    scene.update(0.002)
    robot = scene["robot"]
    try:
        np.testing.assert_allclose(
            robot.root_physx_view.get_masses().cpu(), ARCHER_B2_MASS, rtol=1e-6
        )
        inertia = robot.root_physx_view.get_inertias().cpu().numpy().reshape(2, 3, 3)
        np.testing.assert_allclose(
            inertia,
            np.broadcast_to(np.diag(ARCHER_B2_INERTIA), (2, 3, 3)),
            # The profile rounds physical inertia to five decimal places;
            # the generated asset restores the planner's rectangular arms.
            rtol=0,
            atol=5e-6,
        )
        # GPU direct-state writes do not refresh the CPU scene-query dynamic
        # transform. Verify shape extents at initialization; physical contact
        # below separately verifies the moving body's actual collider.
        query = get_physx_scene_query_interface()
        center = robot.data.root_pos_w[0].cpu().numpy()
        for axis, extent in enumerate(ARCHER_B2_ENVELOPE):
            direction = np.eye(3)[axis]
            hit = query.raycast_closest(
                (center - direction).tolist(), direction.tolist(), 2.0
            )
            assert hit["hit"], (axis, center, hit)
            assert hit["collision"].endswith("/Robot/body/swept_envelope")
            assert abs(hit["distance"] - (1 - extent / 2)) < 2e-4
        pose = robot.data.root_pose_w.clone()
        pose[:, :3] = scene.env_origins + torch.tensor(
            [0.0, 0.0, 3.0], device=robot.device
        )
        pose[:, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=robot.device)
        robot.write_root_pose_to_sim(pose)
        robot.write_root_velocity_to_sim(torch.zeros(2, 6, device=robot.device))
        simulation.step(render=False)
        scene.update(0.002)
        robot.write_root_velocity_to_sim(torch.zeros(2, 6, device=robot.device))
        for _ in range(25):
            scene.write_data_to_sim()
            simulation.step(render=False)
            scene.update(0.002)
        np.testing.assert_allclose(
            robot.data.root_lin_vel_w[:, 2].cpu(), -9.80665 * 0.05, atol=2e-4
        )
        force = torch.zeros(2, 1, 3, device=robot.device)
        torque = force.clone()
        torque[:, 0, 0] = ARCHER_B2_INERTIA[0] * 10.0
        robot.set_external_force_and_torque(force, torque)
        for _ in range(25):
            scene.write_data_to_sim()
            simulation.step(render=False)
            scene.update(0.002)
        np.testing.assert_allclose(
            robot.data.root_ang_vel_b[:, 0].cpu(), 0.5, atol=3e-4
        )
        np.testing.assert_allclose(
            robot.data.root_ang_vel_b[:, 1:].cpu(), 0.0, atol=1e-6
        )
        pose[:, 2] = 0.4
        robot.write_root_pose_to_sim(pose)
        robot.write_root_velocity_to_sim(torch.zeros(2, 6, device=robot.device))
        robot.set_external_force_and_torque(
            torch.zeros_like(force), torch.zeros_like(torque)
        )
        support = []
        for step in range(500):
            scene.write_data_to_sim()
            simulation.step(render=False)
            scene.update(0.002)
            if step >= 250:
                support.append(scene["contact"].data.net_forces_w[:, 0, 2].clone())
        np.testing.assert_allclose(robot.data.root_pos_w[:, 2].cpu(), 0.1, atol=0.002)
        np.testing.assert_allclose(robot.data.root_lin_vel_w.cpu(), 0, atol=0.003)
        # Contact force is an impulse / timestep and oscillates around static
        # support. Verify half-second impulse balance after impact has settled.
        np.testing.assert_allclose(
            torch.stack(support).mean(0).cpu(), ARCHER_B2_MASS * 9.80665, rtol=0.02
        )
    finally:
        simulation.clear_all_callbacks()
        simulation.clear_instance()
