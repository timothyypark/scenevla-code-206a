"""Resolve Rohan's registrations and spawn his visibility/tag API in real USD."""

import importlib
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("AIGP_ISAAC_TESTS") != "1", reason="requires the Isaac test runner"
)


def test_rohan_registrations_construct_current_configs() -> None:
    import gymnasium as gym

    import drone_racer.envs  # noqa: F401

    entries = [
        spec.kwargs["env_cfg_entry_point"]
        for spec in gym.registry.values()
        if isinstance(spec.kwargs.get("env_cfg_entry_point"), str)
        and ".rohan." in spec.kwargs["env_cfg_entry_point"]
    ]
    assert len(entries) == 30
    for entry in entries:
        module, name = entry.split(":")
        cfg = getattr(importlib.import_module(module), name)()
        assert cfg.commands.target.class_type is not None
        assert cfg.scene.robot.spawn is not None


def test_invisible_waypoint_has_no_collision_or_tiny_scale() -> None:
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics

    from drone_racer.tracks.track_generator import generate_track

    stage = omni.usd.get_context().get_stage()
    cfg = (
        generate_track(
            {"probe": {"pos": [0, 0, 0], "yaw": 0, "visible": False}},
            "assets/gate/aigp_physical_qualifier_gate_ben.usda",
        )
        .rigid_objects["gate_probe"]
        .spawn
    )
    assert cfg.scale == (1.0, 1.0, 1.0)
    prim = cfg.func("/World/RohanMergeProbe", cfg)
    assert UsdGeom.Imageable(prim).ComputeVisibility() == "invisible"
    collisions = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert collisions
    assert all(
        not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
        for p in collisions
    )
    assert any(
        "semanticData" in attr.GetName() and attr.Get() == "gate"
        for p in Usd.PrimRange(prim)
        for attr in p.GetAttributes()
    )
    stage.RemovePrim("/World/RohanMergeProbe")
