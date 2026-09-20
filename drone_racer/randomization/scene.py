# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Richik Pal's visual domain randomisation (upstream e805389).

Adaptations retain per-environment USD ownership and add seeded independent streams.
See docs/rohan_richik_integration.md for source history.

Visual domain randomisation for the live-perception tasks: glare, backgrounds, gate gloss, exposure.

The live tasks render the FPV camera over a flat grey dome and the default ground plane, so the detector
has only ever seen gates against a uniform light background. A real venue has glare from windows and
low sun, coloured and textured walls and floors, glossy frames that throw highlights, and auto-exposure
swings. These event terms add that variety to the rendered frames only; physics is untouched.

* ``setup_visual_backdrops`` (startup): four textured walls around each environment's course and a
  textured floor overlay, visual-only meshes (no collision), under ``/World/envs/env_N/VisDR``.
* ``randomize_backdrops`` (interval): new texture and tint per wall / floor, per environment.
* ``randomize_lighting`` (interval, global): dome brightness, tint and texture, and a distant sun whose
  intensity and elevation run from off to a low, blinding angle.
* ``randomize_gate_gloss`` (interval): roughness, metallic and emissive strength of every gate material,
  per gate per environment, so frames pick up specular highlights and washed-out faces.
* ``randomize_camera_exposure`` (interval, global): RTX film ISO and lens flares.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any


def scene_state(env: Any) -> dict:
    """USD handles belong to one environment lifetime, never to the module."""
    return env.__dict__.setdefault("visual_randomization", {})


def scene_rng(env: Any, component: str, index: int = -1) -> random.Random:
    """Independent streams keep one environment's resets out of another's draws."""
    streams = scene_state(env).setdefault("rng", {})
    key = (component, index)
    if key not in streams:
        streams[key] = random.Random(
            f"richik_scene_v1:{env.cfg.seed}:{component}:{index}"
        )
    return streams[key]


def current_stage() -> Any:
    import omni.usd

    context: Any = omni.usd.get_context()
    return context.get_stage()


def textures(texture_dir: str) -> list[str]:
    files = sorted(str(path) for path in Path(texture_dir).glob("*.png"))
    assert files, f"no textures in {texture_dir}"
    return files


def selected_environments(env, env_ids) -> set[int]:
    return set(range(env.num_envs) if env_ids is None else map(int, env_ids))


def shader_environment(shader) -> int:
    return int(str(shader.GetPath()).split("/env_", 1)[1].split("/", 1)[0])


def setup_visual_backdrops(
    env, env_ids, texture_dir: str, margin_m: float = 14.0, wall_height_m: float = 30.0
):
    """Startup: textured walls and floor around every environment's course (env-local coordinates)."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    if scene_state(env).get("backdrops"):
        return
    stage = current_stage()
    pts = [
        tuple(obj.init_state.pos) for obj in env.cfg.scene.track.rigid_objects.values()
    ]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = (
        min(xs) - margin_m,
        max(xs) + margin_m,
        min(ys) - margin_m,
        max(ys) + margin_m,
    )
    h = wall_height_m
    quads = {
        "WallN": [(x0, y1, 0.0), (x1, y1, 0.0), (x1, y1, h), (x0, y1, h)],
        "WallS": [(x1, y0, 0.0), (x0, y0, 0.0), (x0, y0, h), (x1, y0, h)],
        "WallE": [(x1, y1, 0.0), (x1, y0, 0.0), (x1, y0, h), (x1, y1, h)],
        "WallW": [(x0, y0, 0.0), (x0, y1, 0.0), (x0, y1, h), (x0, y0, h)],
        "Floor": [(x0, y0, 0.004), (x1, y0, 0.004), (x1, y1, 0.004), (x0, y1, 0.004)],
    }
    tex = textures(texture_dir)
    made = {}
    for e in range(env.num_envs):
        rng = scene_rng(env, "backdrops", e)
        made[e] = []
        root = f"/World/envs/env_{e}/VisDR"
        UsdGeom.Xform.Define(stage, root)
        for name, q in quads.items():
            path = f"{root}/{name}"
            mesh = UsdGeom.Mesh.Define(stage, path)
            mesh.CreatePointsAttr(
                [Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in q]
            )
            mesh.CreateFaceVertexCountsAttr([4])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            mesh.CreateDoubleSidedAttr(True)
            su, sv = (
                max(1.0, math.dist(q[0], q[1]) / 8.0),
                max(1.0, math.dist(q[1], q[2]) / 8.0),
            )
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
            )
            st.Set(
                Vt.Vec2fArray(
                    [Gf.Vec2f(0, 0), Gf.Vec2f(su, 0), Gf.Vec2f(su, sv), Gf.Vec2f(0, sv)]
                )
            )
            mat = UsdShade.Material.Define(stage, f"{path}_Mat")
            surf = UsdShade.Shader.Define(stage, f"{path}_Mat/Surface")
            surf.CreateIdAttr("UsdPreviewSurface")
            reader = UsdShade.Shader.Define(stage, f"{path}_Mat/StReader")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            texs = UsdShade.Shader.Define(stage, f"{path}_Mat/Tex")
            texs.CreateIdAttr("UsdUVTexture")
            texs.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(rng.choice(tex))
            texs.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            texs.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            texs.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                reader.ConnectableAPI(), "result"
            )
            texs.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                Gf.Vec4f(1.0, 1.0, 1.0, 1.0)
            )
            texs.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            surf.CreateInput(
                "diffuseColor", Sdf.ValueTypeNames.Color3f
            ).ConnectToSource(texs.ConnectableAPI(), "rgb")
            surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
            surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            surf.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
            made[e].append((texs, surf))
    scene_state(env)["backdrops"] = made
    print(
        f"[visual_dr] {sum(map(len, made.values()))} backdrop surfaces over {env.num_envs} envs, {len(tex)} textures",
        flush=True,
    )


def randomize_backdrops(
    env,
    env_ids,
    texture_dir: str,
    brightness=(0.3, 1.3),
    tint=0.25,
    roughness=(0.2, 0.95),
):
    """Interval: a new texture, tint and sheen for every wall and floor."""
    from pxr import Gf

    tex = textures(texture_dir)
    selected = selected_environments(env, env_ids)
    surfaces = [
        pair
        for index, pairs in scene_state(env).get("backdrops", {}).items()
        if index in selected
        for pair in pairs
    ]
    for texs, surf in surfaces:
        rng = scene_rng(env, "backdrops", shader_environment(texs))
        texs.GetInput("file").Set(rng.choice(tex))
        b = rng.uniform(*brightness)
        c = [max(0.0, b * (1.0 + rng.uniform(-tint, tint))) for _ in range(3)]
        texs.GetInput("scale").Set(Gf.Vec4f(c[0], c[1], c[2], 1.0))
        surf.GetInput("roughness").Set(rng.uniform(*roughness))


def randomize_lighting(
    env,
    env_ids,
    dome_path: str = "/World/Light",
    sun_path: str = "/World/Sun",
    dome_intensity=(300.0, 5000.0),
    dome_tint: float = 0.35,
    sun_intensity=(0.0, 12000.0),
    sun_elevation_deg=(3.0, 75.0),
    texture_dir: str = "",
    dome_texture_prob: float = 0.7,
):
    """Interval, global: dome brightness, tint and texture, and a sun from off to a low, glaring angle.

    With ``texture_dir`` the dome also takes one of the backdrop textures most of the time, so the sky seen above the
    walls (the camera looks up 20 deg) is textured and coloured instead of the plain white that filled frame tops.
    """
    from pxr import Gf, UsdGeom, UsdLux

    rng = scene_rng(env, "lighting")
    stage = current_stage()
    dome = stage.GetPrimAtPath(dome_path)
    if dome.IsValid():
        d = UsdLux.DomeLight(dome)
        d.GetIntensityAttr().Set(rng.uniform(*dome_intensity))
        base = rng.uniform(0.55, 1.0)
        d.GetColorAttr().Set(
            Gf.Vec3f(
                *[
                    min(1.0, max(0.0, base + rng.uniform(-dome_tint, dome_tint)))
                    for _ in range(3)
                ]
            )
        )
        if texture_dir:
            use = rng.random() < dome_texture_prob
            (d.GetTextureFileAttr() or d.CreateTextureFileAttr()).Set(
                rng.choice(textures(texture_dir)) if use else ""
            )
    sun = stage.GetPrimAtPath(sun_path)
    if sun.IsValid():
        UsdLux.DistantLight(sun).GetIntensityAttr().Set(rng.uniform(*sun_intensity))
        el = math.radians(rng.uniform(*sun_elevation_deg))
        az = rng.uniform(-math.pi, math.pi)
        toward_ground = Gf.Vec3d(
            -math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)
        )
        quat = Gf.Rotation(Gf.Vec3d(0.0, 0.0, -1.0), toward_ground).GetQuat()
        xf = UsdGeom.Xformable(sun)
        ops = [
            op
            for op in xf.GetOrderedXformOps()
            if op.GetOpType() == UsdGeom.XformOp.TypeOrient
        ]
        op = ops[0] if ops else xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        op.Set(
            Gf.Quatf(quat)
            if op.GetPrecision() == UsdGeom.XformOp.PrecisionFloat
            else Gf.Quatd(quat)
        )


def randomize_gate_gloss(
    env, env_ids, roughness=(0.05, 0.7), metallic=(0.0, 0.5), emissive_scale=(0.2, 1.3)
):
    """Interval: per-gate gloss and emissive strength, for highlights and washed-out faces."""
    from pxr import Gf, Sdf, Usd, UsdShade

    stage = current_stage()
    if "gate_shaders" not in scene_state(env):
        surfaces, emit_tex, emit_const = [], [], []
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if (
                prim.GetTypeName() != "Shader"
                or "/Gate_" not in prim.GetPath().pathString
                or prim.IsInstanceProxy()
            ):
                continue
            sh = UsdShade.Shader(prim)
            sid = sh.GetIdAttr().Get()
            if sid == "UsdPreviewSurface":
                surfaces.append(sh)
                ec = sh.GetInput("emissiveColor")
                if ec and not ec.HasConnectedSource() and ec.Get() is not None:
                    emit_const.append((ec, Gf.Vec3f(ec.Get())))
            elif sid == "UsdUVTexture" and prim.GetName().lower().startswith("emit"):
                emit_tex.append(sh)
        scene_state(env)["gate_shaders"] = (surfaces, emit_tex, emit_const)
        print(
            f"[visual_dr] gate materials: {len(surfaces)} surfaces, {len(emit_tex)} emissive textures, "
            f"{len(emit_const)} constant emissive",
            flush=True,
        )
    surfaces, emit_tex, emit_const = scene_state(env)["gate_shaders"]
    selected = selected_environments(env, env_ids)
    for sh in surfaces:
        if shader_environment(sh) not in selected:
            continue
        rng = scene_rng(env, "materials", shader_environment(sh))
        for name, bounds in (("roughness", roughness), ("metallic", metallic)):
            inp = sh.GetInput(name) or sh.CreateInput(name, Sdf.ValueTypeNames.Float)
            inp.Set(rng.uniform(*bounds))
    for sh in emit_tex:
        if shader_environment(sh) not in selected:
            continue
        rng = scene_rng(env, "materials", shader_environment(sh))
        s = rng.uniform(*emissive_scale)
        (
            sh.GetInput("scale") or sh.CreateInput("scale", Sdf.ValueTypeNames.Float4)
        ).Set(Gf.Vec4f(s, s, s, 1.0))
    for inp, base in emit_const:
        if shader_environment(inp.GetAttr()) not in selected:
            continue
        rng = scene_rng(env, "materials", shader_environment(inp.GetAttr()))
        s = rng.uniform(*emissive_scale)
        inp.Set(Gf.Vec3f(base[0] * s, base[1] * s, base[2] * s))


def randomize_camera_exposure(
    env,
    env_ids,
    film_iso=(50.0, 400.0),
    lens_flare_prob: float = 0.4,
    flare_scale=(0.05, 0.35),
):
    """Interval, global: RTX exposure (film ISO) and lens flares, where this renderer build supports them."""
    import carb.settings

    rng = scene_rng(env, "exposure")
    s = carb.settings.get_settings()
    keys = scene_state(env).setdefault("rtx_keys", {})
    for k in (
        "/rtx/post/tonemap/filmIso",
        "/rtx/post/lensFlares/enabled",
        "/rtx/post/lensFlares/flareScale",
    ):
        if k not in keys:
            keys[k] = s.get(k) is not None
            if not keys[k]:
                print(f"[visual_dr] renderer has no setting {k}; skipped", flush=True)
    if keys["/rtx/post/tonemap/filmIso"]:
        s.set("/rtx/post/tonemap/filmIso", float(rng.uniform(*film_iso)))
    if keys["/rtx/post/lensFlares/enabled"]:
        on = rng.random() < lens_flare_prob
        s.set("/rtx/post/lensFlares/enabled", bool(on))
        if on and keys["/rtx/post/lensFlares/flareScale"]:
            s.set("/rtx/post/lensFlares/flareScale", float(rng.uniform(*flare_scale)))


__all__ = [
    "randomize_backdrops",
    "randomize_camera_exposure",
    "randomize_gate_gloss",
    "randomize_lighting",
    "setup_visual_backdrops",
]
