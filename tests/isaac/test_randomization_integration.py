"""Actual USD/PhysX reset isolation, repeated gate geometry and visual materials."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

pytestmark = pytest.mark.skipif(
    os.environ.get("AIGP_ISAAC_TESTS") != "1", reason="requires launched Isaac runtime"
)


def test_gate_and_scene_randomization_respect_environment_boundaries(
    tmp_path: Path,
) -> None:
    from isaaclab.envs import ManagerBasedRLEnv
    from pxr import UsdGeom

    from drone_racer.envs.physical_training import PhysicalTrainingEnvCfg
    from drone_racer.randomization.events import randomize_gate_poses
    from drone_racer.randomization.scene import (
        current_stage,
        randomize_backdrops,
        randomize_gate_gloss,
        scene_state,
        setup_visual_backdrops,
    )
    from drone_racer.tracks.track_generator import build_scene_cfg

    cfg = PhysicalTrainingEnvCfg()
    cfg.scene.num_envs = 2
    cfg.scene.track, _, _ = build_scene_cfg("aigp_costa_mesa_2lap_splits.yaml")
    cfg.commands.target.course_stations = 24
    cfg.commands.target.gate_alternatives = ()
    cfg.commands.target.loop_track = False
    cfg.commands.target.laps_to_complete = 0
    cfg.commands.target.finish_line = ()
    cfg.commands.target.randomise_start = None
    cfg.commands.target.gate_lineup_distance = None
    env = ManagerBasedRLEnv(cfg=cfg)
    try:
        env.reset()
        track = env.scene["track"]
        original = track.data.object_link_pose_w.clone()
        ids = torch.tensor([0], device=env.device)
        randomize_gate_poses(
            env,
            ids,
            pos_range={"x": (-0.25, 0.25), "y": (-0.25, 0.25)},
            yaw_range=(-0.1, 0.1),
            scale_range=(0.98, 1.02),
            fixed_indices=(11, 23),
        )
        actual = track.data.object_link_pose_w
        torch.testing.assert_close(actual[1], original[1])
        torch.testing.assert_close(actual[0, :12], actual[0, 12:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual[0, [11, 23]], original[0, [11, 23]])
        assert float(actual[0, 8, 2] - actual[0, 9, 2]) == pytest.approx(2.7, abs=1e-5)
        assert not torch.allclose(actual[0, 0], original[0, 0])
        command = env.command_manager.get_term("target")
        command.next_gate_idx[:] = 0
        command._update_command()
        center = command.target_gate_inner_corners_w.mean(1)
        torch.testing.assert_close(center[:, :2], actual[:, 0, :2])

        stage = current_stage()
        assert (
            UsdGeom.Imageable(stage.GetPrimAtPath("/World/envs/env_0/Gate_1"))
            .GetVisibilityAttr()
            .Get()
            != "invisible"
        )
        assert (
            UsdGeom.Imageable(stage.GetPrimAtPath("/World/envs/env_0/Gate_13"))
            .GetVisibilityAttr()
            .Get()
            == "invisible"
        )
        Image.new("RGB", (4, 4), (128, 128, 128)).save(tmp_path / "texture.png")
        setup_visual_backdrops(env, None, str(tmp_path))
        materials = scene_state(env)["backdrops"]
        original_tint = materials[1][0][0].GetInput("scale").Get()
        randomize_backdrops(env, ids, str(tmp_path), brightness=(0.5, 0.5), tint=0)
        np.testing.assert_allclose(
            materials[0][0][0].GetInput("scale").Get(), [0.5, 0.5, 0.5, 1]
        )
        assert materials[1][0][0].GetInput("scale").Get() == original_tint
        randomize_gate_gloss(env, ids, roughness=(0.33, 0.33))
        surfaces = scene_state(env)["gate_shaders"][0]
        assert surfaces
        assert all(
            shader.GetInput("roughness").Get() == pytest.approx(0.33)
            for shader in surfaces
            if "/env_0/" in str(shader.GetPath())
        )
    finally:
        env.close()
