"""Scriptable scene appearance presets derived from Richik Pal's e805389.

This module imports no Isaac runtime. Bounds are training priors, independent
of measured dynamics, gate placement and sensor corruption.
"""

import hashlib
import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

TEXTURES = Path(__file__).resolve().parents[2] / "maps/assets/textures/visual_dr"
COMPONENTS = ("backdrops", "lighting", "materials", "exposure")


@dataclass(frozen=True)
class ScenePreset:
    name: str
    components: tuple[str, ...] = COMPONENTS
    texture_dir: str = str(TEXTURES)
    backdrop_interval_s: tuple[float, float] = (3.0, 6.0)
    lighting_interval_s: tuple[float, float] = (2.0, 4.0)
    exposure_interval_s: tuple[float, float] = (2.0, 5.0)
    brightness: tuple[float, float] = (0.5, 1.2)
    tint: float = 0.2
    dome_intensity: tuple[float, float] = (600.0, 3500.0)
    sun_intensity: tuple[float, float] = (0.0, 6000.0)
    roughness: tuple[float, float] = (0.15, 0.7)
    metallic: tuple[float, float] = (0.0, 0.25)
    emissive_scale: tuple[float, float] = (0.5, 1.2)
    film_iso: tuple[float, float] = (80.0, 250.0)
    lens_flare_prob: float = 0.2


PRESETS = {
    "nominal": ScenePreset("nominal", components=()),
    "costa-mesa": ScenePreset("costa-mesa"),
    # Richik's original full ranges, kept as a declared stress condition.
    "richik-stress": ScenePreset(
        "richik-stress",
        brightness=(0.3, 1.3),
        tint=0.25,
        dome_intensity=(300.0, 5000.0),
        sun_intensity=(0.0, 12000.0),
        roughness=(0.05, 0.7),
        metallic=(0.0, 0.5),
        emissive_scale=(0.2, 1.3),
        film_iso=(50.0, 400.0),
        lens_flare_prob=0.4,
    ),
}


def selected_preset() -> ScenePreset:
    config = PRESETS[os.environ.get("AIGP_SCENE_PRESET", "costa-mesa")]
    if "AIGP_SCENE_COMPONENTS" in os.environ:
        components = tuple(filter(None, os.environ["AIGP_SCENE_COMPONENTS"].split(",")))
        assert set(components) <= set(COMPONENTS)
        config = replace(config, components=components)
    return config


def scene_manifest(config: ScenePreset, seed: int) -> dict:
    files = sorted(Path(config.texture_dir).glob("*.png"))
    assert not config.components or files, "scene texture bundle is missing"
    return {
        "author": "Richik Pal <richik.pal@berkeley.edu>",
        "upstream_commit": "e8053899a867e151ec2e3a79a009b85594bfa911",
        "seed": seed,
        "seed_scheme": "richik_scene_v1:seed:component:environment_index; global index=-1",
        "preset": asdict(config),
        "scope": "Appearance priors only. Lighting/exposure are renderer-global; materials/backdrops are per environment.",
        "texture_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        },
        "implementation_sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in ("presets.py", "scene.py")
        },
    }


def attach_scene_randomization(cfg: Any) -> None:
    """Attach selected components to any Isaac scene with a track and dome."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.managers import EventTermCfg

    from drone_racer.randomization import scene

    preset = selected_preset()
    if "AIGP_SCENE_SEED" in os.environ:
        cfg.seed = int(os.environ["AIGP_SCENE_SEED"])
    for name in ("backdrops_setup", "backdrops", "lighting", "gate_gloss", "exposure"):
        setattr(cfg.events, "vis_" + name, None)
    if "backdrops" in preset.components:
        cfg.events.vis_backdrops_setup = EventTermCfg(
            func=scene.setup_visual_backdrops,
            mode="startup",
            params={"texture_dir": preset.texture_dir},
        )
        cfg.events.vis_backdrops = EventTermCfg(
            func=scene.randomize_backdrops,
            mode="interval",
            is_global_time=True,
            interval_range_s=preset.backdrop_interval_s,
            params={
                "texture_dir": preset.texture_dir,
                "brightness": preset.brightness,
                "tint": preset.tint,
            },
        )
    if "lighting" in preset.components:
        cfg.scene.sun = AssetBaseCfg(
            prim_path="/World/Sun",
            spawn=sim_utils.DistantLightCfg(
                intensity=2500.0, angle=0.8, color=(1.0, 0.97, 0.9)
            ),
        )
        cfg.events.vis_lighting = EventTermCfg(
            func=scene.randomize_lighting,
            mode="interval",
            is_global_time=True,
            interval_range_s=preset.lighting_interval_s,
            params={
                "texture_dir": preset.texture_dir,
                "dome_intensity": preset.dome_intensity,
                "sun_intensity": preset.sun_intensity,
            },
        )
    if "materials" in preset.components:
        cfg.events.vis_gate_gloss = EventTermCfg(
            func=scene.randomize_gate_gloss,
            mode="interval",
            is_global_time=True,
            interval_range_s=preset.backdrop_interval_s,
            params={
                "roughness": preset.roughness,
                "metallic": preset.metallic,
                "emissive_scale": preset.emissive_scale,
            },
        )
    if "exposure" in preset.components:
        cfg.events.vis_exposure = EventTermCfg(
            func=scene.randomize_camera_exposure,
            mode="interval",
            is_global_time=True,
            interval_range_s=preset.exposure_interval_s,
            params={
                "film_iso": preset.film_iso,
                "lens_flare_prob": preset.lens_flare_prob,
            },
        )
    output = os.environ.get("AIGP_SCENE_MANIFEST")
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(scene_manifest(preset, cfg.seed), indent=2) + "\n")
