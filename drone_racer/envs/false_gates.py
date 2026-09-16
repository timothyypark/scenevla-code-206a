# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""False gates: non-scored, detector-visible gate prims along the racing line.

WHY. The live-perception task (:mod:`drone_racer.envs.q2_live_perception`)
feeds the policy corners from the REAL YOLO gate detector run on the FPV camera
the deployment stack carries -- a pinhole tilted 20 deg UP from body +x
(:data:`drone_racer.assets.cameras.AIGP_CAMERA`, vertical half-FOV 29.4 deg).
On a descending leg the policy pitches nose-down to accelerate, the boresight
drops, the next gate leaves the top of the frame and the detector has nothing
to fire on. :func:`~drone_racer.mdp.observations_live.gate_corners_live` then
holds the last detection for ``hold_steps`` and falls back to the analytic map
projection, so exactly on the legs that need the tightest control the
target-gate channel is a stale-or-synthetic signal, and the policy dies at the
descent ("THE WALL", ``docs/live_perception_experiments.md``). Richik's idea:
put MORE gates in the camera's field of view -- extra AI-GP-skinned gate prims
spaced along the chord between consecutive real gates, denser where the course
turns -- so there is always a nearby gate face for the detector to see and the
perception channel stays continuous through the descent.

WHAT THEY ARE NOT. False gates are a training aid, nothing else:

* **Not scored.** They are a SEPARATE scene asset (scene key
  :data:`FALSE_GATES_NAME`, prims ``{ENV_REGEX_NS}/FalseGate_<a>to<b>_<k>``),
  never members of the ``track`` collection.
  :class:`~drone_racer.mdp.commands.GateTargetingCommand` reads
  ``env.scene[cfg.track_name]`` only (``track_name="track"``,
  ``envs/qualifier1_106b.py:116``) and sizes every buffer, metric and index
  off ``self.track.num_objects`` (``mdp/commands.py:68``), so a false gate can
  never be the target or the look-ahead, never earns ``gate_passed_flat``
  credit, never feeds ``progress_side_routed``, never trips
  ``reverse_gate_crossing`` and never counts toward ``track_complete``.
* **Not collidable.** The gate USD's four bar cubes carry
  ``PhysicsCollisionAPI`` (the skin quads carry none). The spawn config sets
  ``CollisionPropertiesCfg(collision_enabled=False)``, which
  ``_spawn_from_usd_file`` applies through ``apply_nested`` to every collider
  under the prim (IsaacLab ``sim/spawners/from_files/from_files.py:294-296``,
  ``sim/utils.py:138-206``), so no PhysX shape exists and the robot's
  unfiltered ``ContactSensor`` (``illegal_contact`` termination,
  ``worst_crash_penalty``) can never register one. Flying through, or into, a
  false gate costs nothing.
* **Switchable and anneal-able.** The default build puts them in a
  ``RigidObjectCollection`` of kinematic bodies and registers a reset event
  (:func:`place_false_gates`) that re-derives their poses from the CURRENT
  (jittered) real gate poses every episode and, on a step-count schedule,
  parks a growing fraction of episodes' false gates far below the floor, so
  the policy is weaned off them before evaluation. The eval/PLAY config simply
  never calls :func:`attach_false_gates`; :func:`attach_false_gates_from_env`
  lets a launch command toggle them without editing the task file.

GEOMETRY. A real gate pose is the PRIM origin at the frame bottom; the flyable
opening is ``gate_center_z_offset`` (1.36 m) above it. A false gate at fraction
``t`` of leg ``a -> b`` is the affine interpolation of the two prim poses,
which is identical to interpolating the two opening centres because the offset
is a constant vertical shift -- so it sits ON the descent at the interpolated
height. Its yaw faces along the leg (``yaw_mode="leg"``): the gate's local +x
is the pass direction (``GateTargetingCommand._update_command`` credits a
crossing from local -x to +x), so aligning +x with ``b - a`` presents the face
square to the incoming drone. That is also how the real course is oriented
(gate 2's yaw is -30.0 deg; the 1->2 leg heading is -29.3 deg).

NUMBERING. Legs are named by the track YAML's gate ids ("1".."17"; race index
``id - 1``). On ``q2_17gate_official.yaml`` leg 1->2 -- the leg this was asked
for -- is a +2.47 m CLIMB over 18.0 m; the descents into "the wall" are 2->3
(-0.70 m over 8.7 m) and 3->4 (-1.13 m over 12.2 m, 60 deg heading change).
:func:`describe_legs` prints the table; :data:`DESCENT_LEGS` names those two.

Nothing here imports IsaacLab at module scope, so the geometry helpers and the
event term are importable (and unit-testable) without a simulator; the two
functions that build IsaacLab configs import it lazily.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

__all__ = [
    "FALSE_GATES_NAME",
    "DEFAULT_LEGS",
    "DESCENT_LEGS",
    "FalseGateSpec",
    "attach_false_gates",
    "attach_false_gates_from_env",
    "describe_legs",
    "false_gate_layout",
    "false_gate_poses_w",
    "place_false_gates",
    "active_probability",
]

FALSE_GATES_NAME = "false_gates"
"""Scene key of the false-gate collection (``env.scene["false_gates"]``)."""

DEFAULT_USD = "aigp_gate.usda"
"""The AI-GP-skinned gate the detector was trained on; resolved next to the
real gates' asset (same directory) when given as a bare file name."""

DEFAULT_LEGS: tuple[tuple[int, int], ...] = ((1, 2),)
"""Legs that get false gates when none are named (YAML gate ids)."""

DESCENT_LEGS: tuple[tuple[int, int], ...] = ((2, 3), (3, 4))
"""The two descending legs into gate 4 on ``q2_17gate_official.yaml``."""

PARK_Z = -500.0
"""World z a de-activated false gate is parked at. Far enough below the ground
plane that even a 30 deg nose-down camera 60 m away has it 80 deg below the
horizon, well outside the 29.4 deg vertical half-FOV."""

GATE_CENTER_Z_OFFSET = 1.36
"""Prim origin -> opening centre (``commands.target.gate_center_z_offset``).
Informational only: interpolating prim origins already interpolates centres."""

_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass(frozen=True)
class FalseGateSpec:
    """One false gate: where it goes and which leg it decorates.

    ``pos``/``yaw`` are the NOMINAL env-local prim pose, computed from the track
    cfg's ``init_state`` (the un-jittered YAML course). At run time
    :func:`place_false_gates` recomputes the pose from the live, jittered real
    gates, so these are what the prim is spawned at and what a static build
    keeps.
    """

    name: str
    """Prim name and collection object name, ``FalseGate_<a>to<b>_<k>``."""
    leg: tuple[str, str]
    """YAML gate ids ``(a, b)`` of the leg."""
    leg_index: tuple[int, int]
    """Indices of ``a`` and ``b`` in the ``track`` collection (YAML order)."""
    fraction: float
    """Position along the leg, 0 at gate ``a`` and 1 at gate ``b``."""
    pos: tuple[float, float, float]
    """Nominal prim origin (frame bottom), env-local metres."""
    yaw: float
    """Nominal yaw (rad) about world +z; local +x = pass direction."""


# --------------------------------------------------------------------------- #
# Pure geometry (no IsaacLab)
# --------------------------------------------------------------------------- #


def yaw_from_quat_wxyz(q: Sequence[float]) -> float:
    """Yaw (rad) of a ``(w, x, y, z)`` quaternion (gates are yaw-only)."""
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_wxyz_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    """``(w, x, y, z)`` quaternion for a rotation of ``yaw`` about +z."""
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def leg_fractions(per_leg: int, fractions: Sequence[float] | None = None) -> tuple[float, ...]:
    """Where along a leg the false gates go.

    ``fractions`` wins when given; otherwise ``per_leg`` gates are spaced
    evenly with equal gaps at both ends -- ``per_leg=2`` is ``(1/3, 2/3)``,
    ``per_leg=1`` is ``(1/2,)``, ``per_leg=3`` is ``(1/4, 1/2, 3/4)``.
    """
    if fractions is not None:
        out = tuple(float(f) for f in fractions)
    else:
        if per_leg < 0:
            raise ValueError(f"per_leg must be >= 0, got {per_leg}")
        out = tuple((k + 1) / (per_leg + 1) for k in range(per_leg))
    for f in out:
        if not (0.0 < f < 1.0):
            raise ValueError(f"false-gate fractions must lie strictly inside (0, 1); got {out}")
    return out


def interpolate_leg(
    pos_a: Sequence[float],
    yaw_a: float,
    pos_b: Sequence[float],
    yaw_b: float,
    fractions: Sequence[float],
    yaw_mode: str = "leg",
) -> list[tuple[tuple[float, float, float], float]]:
    """Poses at ``fractions`` of the straight chord from ``pos_a`` to ``pos_b``.

    Args:
        pos_a: Prim origin of the leg's first gate.
        yaw_a: Its yaw (rad).
        pos_b: Prim origin of the leg's second gate.
        yaw_b: Its yaw (rad).
        fractions: Chord fractions in ``(0, 1)``.
        yaw_mode: ``"leg"`` faces every false gate along the chord direction
            ``atan2(dy, dx)``; ``"lerp"`` interpolates the two real gates' yaws
            along the shortest arc (useful on a sharp turn where the real
            gates are not square to the chord).

    Returns:
        ``[(pos, yaw), ...]`` in the order of ``fractions``.
    """
    ax, ay, az = (float(v) for v in pos_a)
    bx, by, bz = (float(v) for v in pos_b)
    dx, dy, dz = bx - ax, by - ay, bz - az
    if yaw_mode == "leg":
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            raise ValueError("leg has no horizontal extent; cannot orient a false gate along it")
        heading = math.atan2(dy, dx)
    elif yaw_mode == "lerp":
        heading = None
    else:
        raise ValueError(f"yaw_mode must be 'leg' or 'lerp', got {yaw_mode!r}")
    out = []
    for t in fractions:
        pos = (ax + t * dx, ay + t * dy, az + t * dz)
        yaw = heading if heading is not None else _wrap_pi(yaw_a + t * _wrap_pi(yaw_b - yaw_a))
        out.append((pos, float(yaw)))
    return out


def _gate_key(gate_id: int | str) -> str:
    """``rigid_objects`` key for a YAML gate id (``generate_track`` names them ``gate_<id>``)."""
    return f"gate_{gate_id}"


def track_gate_poses(track_cfg: Any) -> dict[str, tuple[tuple[float, float, float], float, int]]:
    """Nominal ``{yaml_id: (pos, yaw, collection_index)}`` from a track collection cfg.

    Reads ``track_cfg.rigid_objects[<name>].init_state`` -- the same numbers
    :func:`~drone_racer.tracks.track_generator.generate_track` wrote from the
    YAML -- so it follows whatever track the scene actually carries. The
    collection index is the key's position in ``rigid_objects``, which is the
    order ``RigidObjectCollection.object_names`` is built in.
    """
    out: dict[str, tuple[tuple[float, float, float], float, int]] = {}
    for index, (name, obj) in enumerate(track_cfg.rigid_objects.items()):
        if not name.startswith("gate_"):
            continue
        gate_id = name[len("gate_") :]
        pos = tuple(float(v) for v in obj.init_state.pos)
        yaw = yaw_from_quat_wxyz(obj.init_state.rot)
        out[gate_id] = (pos, yaw, index)
    if not out:
        raise ValueError("track collection cfg has no 'gate_<id>' rigid objects")
    return out


def false_gate_layout(
    track_cfg: Any,
    legs: Sequence[tuple[int | str, int | str]] = DEFAULT_LEGS,
    per_leg: int = 2,
    *,
    fractions: Sequence[float] | None = None,
    yaw_mode: str = "leg",
) -> list[FalseGateSpec]:
    """Nominal false-gate specs for ``legs`` of the track described by ``track_cfg``.

    Args:
        track_cfg: The scene's ``track`` :class:`RigidObjectCollectionCfg`
            (only ``rigid_objects[name].init_state`` is read).
        legs: ``(a, b)`` pairs of YAML gate ids. Consecutive ids give the
            racing line; nothing stops a non-consecutive pair, but a false gate
            on a chord the drone does not fly is a distraction, not an aid.
        per_leg: False gates per leg when ``fractions`` is not given. Use more
            on legs with sharp turns (denser signal), fewer on straights.
        fractions: Explicit chord fractions applied to EVERY leg (overrides
            ``per_leg``).
        yaw_mode: See :func:`interpolate_leg`.

    Returns:
        Specs in leg order, then chord order. Names are unique per
        ``(leg, k)``; naming a leg twice raises.
    """
    gates = track_gate_poses(track_cfg)
    fracs = leg_fractions(per_leg, fractions)
    specs: list[FalseGateSpec] = []
    seen: set[str] = set()
    for a, b in legs:
        a_id, b_id = str(a), str(b)
        for gid in (a_id, b_id):
            if gid not in gates:
                raise KeyError(f"gate id {gid!r} not in track (have {sorted(gates, key=int)})")
        if a_id == b_id:
            raise ValueError(f"leg ({a_id}, {b_id}) is degenerate")
        (pos_a, yaw_a, ia), (pos_b, yaw_b, ib) = gates[a_id], gates[b_id]
        for k, (pos, yaw) in enumerate(interpolate_leg(pos_a, yaw_a, pos_b, yaw_b, fracs, yaw_mode)):
            name = f"FalseGate_{a_id}to{b_id}_{k}"
            if name in seen:
                raise ValueError(f"leg ({a_id}, {b_id}) listed twice")
            seen.add(name)
            specs.append(
                FalseGateSpec(
                    name=name,
                    leg=(a_id, b_id),
                    leg_index=(ia, ib),
                    fraction=fracs[k],
                    pos=pos,
                    yaw=yaw,
                )
            )
    return specs


def describe_legs(track_cfg: Any, legs: Sequence[tuple[int | str, int | str]] | None = None) -> str:
    """A table of leg length, climb, grade and heading change, to choose legs by.

    ``legs=None`` lists every consecutive pair in YAML order.
    """
    gates = track_gate_poses(track_cfg)
    ids = sorted(gates, key=lambda s: int(s) if s.isdigit() else s)
    pairs = list(legs) if legs is not None else list(zip(ids[:-1], ids[1:]))
    lines = ["leg      len_m   dz_m  grade_deg  heading_deg  turn_deg(yaw_b-yaw_a)"]
    for a, b in pairs:
        (pa, ya, _), (pb, yb, _) = gates[str(a)], gates[str(b)]
        dx, dy, dz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        length = math.hypot(dx, dy)
        grade = math.degrees(math.atan2(dz, length)) if length > 0 else float("nan")
        heading = math.degrees(math.atan2(dy, dx))
        turn = math.degrees(_wrap_pi(yb - ya))
        lines.append(f"{a:>2}->{b:<3} {length:6.2f} {dz:+6.2f}   {grade:+6.2f}     {heading:+7.1f}     {turn:+7.1f}")
    return "\n".join(lines)


def resolve_usd_path(track_cfg: Any, usd: str = DEFAULT_USD) -> str:
    """Absolute path of the false-gate asset.

    Absolute paths pass through; a path with a directory component is taken
    relative to the ``drone_racer`` package (as ``track_generator`` does); a
    bare file name is looked up next to the real gates' asset, mirroring how
    ``q2_live_perception._attach_live_perception`` swaps the skin.
    """
    if os.path.isabs(usd):
        return usd
    if os.sep in usd:
        return os.path.join(_PACKAGE_DIR, usd)
    first = next(iter(track_cfg.rigid_objects.values()))
    return os.path.join(os.path.dirname(first.spawn.usd_path), usd)


# --------------------------------------------------------------------------- #
# Scene attachment (IsaacLab imported lazily)
# --------------------------------------------------------------------------- #


def attach_false_gates(
    cfg: Any,
    legs: Sequence[tuple[int | str, int | str]] = DEFAULT_LEGS,
    per_leg: int = 2,
    usd: str = DEFAULT_USD,
    *,
    fractions: Sequence[float] | None = None,
    yaw_mode: str = "leg",
    mode: str = "collection",
    scene_name: str = FALSE_GATES_NAME,
    track_name: str = "track",
    follow_track: bool = True,
    active_until_step: int = 0,
    fade_end_step: int = 0,
    active_prob_final: float = 0.0,
    independent_per_gate: bool = False,
    park_z: float = PARK_Z,
    event_name: str = "place_false_gates",
) -> list[FalseGateSpec]:
    """Add false gates to an env cfg. Call from the task's ``__post_init__``.

    Two builds:

    ``mode="collection"`` (default)
        One ``RigidObjectCollectionCfg`` at ``cfg.scene.<scene_name>`` of
        kinematic, gravity-free, **collision-disabled** copies of ``usd`` at
        the nominal poses, plus a ``reset``-mode event
        ``cfg.events.<event_name>`` running :func:`place_false_gates`, which
        re-derives the poses from the live real-gate poses each episode (so
        the ``randomize_gate_poses`` jitter is followed) and applies the
        anneal schedule. Register it AFTER the base ``__post_init__`` so it
        runs after ``randomize_gates`` / ``gate_overrides`` (event terms run in
        insertion order, ``EventManager._prepare_terms``).

    ``mode="static"``
        One visual-only ``AssetBaseCfg`` per false gate (``rigid_body_enabled``
        and ``collision_enabled`` both False): no physics body at all, no
        event, no anneal beyond not calling this function. The fallback if
        PhysX objects to a shapeless kinematic body (see the module notes).

    Anneal (collection mode): the fraction of episodes whose false gates are
    ACTIVE is 1.0 until ``env.common_step_counter >= active_until_step``, then
    falls linearly to ``active_prob_final`` at ``fade_end_step``, and stays
    there. ``fade_end_step <= active_until_step`` (the default ``0, 0``) means
    always on. The counter advances once per policy step (``num_steps_per_env``
    per iteration -- 128 on the Q2 runners -- times 1, not times ``num_envs``),
    the same clock ``detector_blend_warmup_steps`` uses. Inactive false gates
    are parked at ``z = park_z`` with their x/y kept; ``independent_per_gate``
    draws the coin per false gate instead of once per environment.

    Args:
        cfg: The ``ManagerBasedRLEnvCfg`` being built (needs ``.scene.<track_name>``
            and, in collection mode, ``.events``).
        legs: ``(a, b)`` YAML gate-id pairs. See :data:`DESCENT_LEGS`.
        per_leg: False gates per leg (evenly spaced) unless ``fractions``.
        usd: Gate asset; ``"aigp_gate.usda"`` is the detector-recognisable skin.
        fractions: Explicit chord fractions for every leg.
        yaw_mode: ``"leg"`` (face along the chord) or ``"lerp"``.
        mode: ``"collection"`` or ``"static"``.
        scene_name: Scene key of the collection (collection mode).
        track_name: Scene key of the REAL gate collection.
        follow_track: Collection mode: re-derive poses from the live real gates
            at every reset (True) or from the nominal spawn poses (False).
        active_until_step: Anneal: last step at which every episode is aided.
        fade_end_step: Anneal: step at which ``active_prob_final`` is reached.
        active_prob_final: Anneal floor (0.0 removes them entirely).
        independent_per_gate: Anneal coin per false gate rather than per env.
        park_z: Parking height for inactive false gates.
        event_name: Name of the registered reset event (collection mode).

    Returns:
        The :class:`FalseGateSpec` list that was attached (also useful for
        logging / the viewer).
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg

    track_cfg = getattr(cfg.scene, track_name)
    specs = false_gate_layout(track_cfg, legs, per_leg, fractions=fractions, yaw_mode=yaw_mode)
    usd_path = resolve_usd_path(track_cfg, usd)
    if not specs:
        return specs

    if mode == "collection":
        from isaaclab.managers import EventTermCfg

        rigid_objects = {
            spec.name: RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{spec.name}",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=usd_path,
                    # Same body flags as the real gates (track_generator.generate_track)...
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        kinematic_enabled=True,
                        disable_gravity=True,
                    ),
                    # ...but no colliders: applied nested to the four bar cubes.
                    collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                    scale=(1.0, 1.0, 1.0),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=spec.pos, rot=quat_wxyz_from_yaw(spec.yaw)
                ),
            )
            for spec in specs
        }
        setattr(cfg.scene, scene_name, RigidObjectCollectionCfg(rigid_objects=rigid_objects))
        setattr(
            cfg.events,
            event_name,
            EventTermCfg(
                func=place_false_gates,
                mode="reset",
                params={
                    "false_gates_name": scene_name,
                    "track_name": track_name,
                    "leg_index": [list(spec.leg_index) for spec in specs],
                    "fractions": [spec.fraction for spec in specs],
                    "yaw_mode": yaw_mode,
                    "follow_track": follow_track,
                    "active_until_step": int(active_until_step),
                    "fade_end_step": int(fade_end_step),
                    "active_prob_final": float(active_prob_final),
                    "independent_per_gate": bool(independent_per_gate),
                    "park_z": float(park_z),
                },
            ),
        )
    elif mode == "static":
        for spec in specs:
            setattr(
                cfg.scene,
                spec.name.lower(),
                AssetBaseCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/{spec.name}",
                    spawn=sim_utils.UsdFileCfg(
                        usd_path=usd_path,
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=False),
                        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                        scale=(1.0, 1.0, 1.0),
                    ),
                    init_state=AssetBaseCfg.InitialStateCfg(
                        pos=spec.pos, rot=quat_wxyz_from_yaw(spec.yaw)
                    ),
                ),
            )
    else:
        raise ValueError(f"mode must be 'collection' or 'static', got {mode!r}")
    return specs


def _parse_legs(text: str) -> tuple[tuple[str, str], ...]:
    """``"1-2,2-3"`` -> ``(("1", "2"), ("2", "3"))``; ``"descent"`` -> :data:`DESCENT_LEGS`."""
    text = text.strip()
    if text.lower() == "descent":
        return tuple((str(a), str(b)) for a, b in DESCENT_LEGS)
    legs = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        a, b = item.replace("->", "-").split("-")
        legs.append((a.strip(), b.strip()))
    return tuple(legs)


def attach_false_gates_from_env(cfg: Any, **defaults: Any) -> list[FalseGateSpec] | None:
    """:func:`attach_false_gates` driven by environment variables, for launch-time toggling.

    * ``FALSE_GATES`` -- ``0``/``off``/``false``/empty disables (returns None);
      anything else enables. Unset = enabled (so the task file decides).
    * ``FALSE_GATES_LEGS`` -- ``"1-2,2-3"`` or ``"descent"``.
    * ``FALSE_GATES_PER_LEG`` -- integer.
    * ``FALSE_GATES_FADE`` -- ``"<active_until_step>:<fade_end_step>"``.
    * ``FALSE_GATES_MODE`` -- ``collection`` or ``static``.

    ``defaults`` are the keyword arguments to fall back on.
    """
    flag = os.environ.get("FALSE_GATES")
    if flag is not None and flag.strip().lower() in ("", "0", "off", "false", "no"):
        return None
    kwargs: dict[str, Any] = dict(defaults)
    legs_env = os.environ.get("FALSE_GATES_LEGS")
    if legs_env:
        kwargs["legs"] = _parse_legs(legs_env)
    per_leg_env = os.environ.get("FALSE_GATES_PER_LEG")
    if per_leg_env:
        kwargs["per_leg"] = int(per_leg_env)
    fade_env = os.environ.get("FALSE_GATES_FADE")
    if fade_env:
        start, end = (int(v) for v in fade_env.split(":"))
        kwargs["active_until_step"], kwargs["fade_end_step"] = start, end
    mode_env = os.environ.get("FALSE_GATES_MODE")
    if mode_env:
        kwargs["mode"] = mode_env
    return attach_false_gates(cfg, **kwargs)


# --------------------------------------------------------------------------- #
# Runtime: reset event and pose query (torch only)
# --------------------------------------------------------------------------- #


def active_probability(
    step: int | float, active_until_step: int, fade_end_step: int, active_prob_final: float
) -> float:
    """Probability an episode starting at ``step`` has its false gates active.

    1.0 up to ``active_until_step``; linear to ``active_prob_final`` at
    ``fade_end_step``; constant after. ``fade_end_step <= active_until_step``
    means never fade.
    """
    if fade_end_step <= active_until_step:
        return 1.0
    if step <= active_until_step:
        return 1.0
    if step >= fade_end_step:
        return float(active_prob_final)
    w = (float(step) - active_until_step) / float(fade_end_step - active_until_step)
    return 1.0 + w * (float(active_prob_final) - 1.0)


def _yaw_from_quat_t(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _quat_from_yaw_t(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    zero = torch.zeros_like(half)
    return torch.stack([half.cos(), zero, zero, half.sin()], dim=-1)


def _wrap_pi_t(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


def _interpolate_poses_t(
    gate_pose_w: torch.Tensor,
    leg_index: Sequence[Sequence[int]],
    fractions: Sequence[float],
    yaw_mode: str,
) -> torch.Tensor:
    """``(N, F, 7)`` false-gate poses from ``(N, G, 7)`` real-gate poses."""
    device = gate_pose_w.device
    ia = torch.as_tensor([p[0] for p in leg_index], dtype=torch.long, device=device)
    ib = torch.as_tensor([p[1] for p in leg_index], dtype=torch.long, device=device)
    t = torch.as_tensor(list(fractions), dtype=gate_pose_w.dtype, device=device).view(1, -1, 1)
    pa = gate_pose_w[:, ia, :3]  # (N, F, 3)
    pb = gate_pose_w[:, ib, :3]
    pos = pa + t * (pb - pa)
    if yaw_mode == "leg":
        d = pb - pa
        yaw = torch.atan2(d[..., 1], d[..., 0])
    elif yaw_mode == "lerp":
        ya = _yaw_from_quat_t(gate_pose_w[:, ia, 3:7])
        yb = _yaw_from_quat_t(gate_pose_w[:, ib, 3:7])
        yaw = _wrap_pi_t(ya + t[..., 0] * _wrap_pi_t(yb - ya))
    else:
        raise ValueError(f"yaw_mode must be 'leg' or 'lerp', got {yaw_mode!r}")
    return torch.cat([pos, _quat_from_yaw_t(yaw)], dim=-1)


def false_gate_poses_w(
    env: Any,
    leg_index: Sequence[Sequence[int]],
    fractions: Sequence[float],
    *,
    track_name: str = "track",
    yaw_mode: str = "leg",
    env_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Where the false gates belong RIGHT NOW, from the live real-gate poses.

    Returns ``(len(env_ids), F, 7)`` world-frame ``[pos, quat_wxyz]`` -- the
    prim origins, i.e. the same convention as ``track.data.object_link_pose_w``.
    Add ``(0, 0, 1.36)`` for opening centres. This is the "false-gate map" an
    association step can be handed (see the module notes on mis-association).
    """
    track = env.scene[track_name]
    pose = track.data.object_link_pose_w
    if env_ids is not None:
        pose = pose[env_ids]
    return _interpolate_poses_t(pose, leg_index, fractions, yaw_mode)


def place_false_gates(
    env: Any,
    env_ids: torch.Tensor | None,
    false_gates_name: str = FALSE_GATES_NAME,
    track_name: str = "track",
    leg_index: Sequence[Sequence[int]] = (),
    fractions: Sequence[float] = (),
    yaw_mode: str = "leg",
    follow_track: bool = True,
    active_until_step: int = 0,
    fade_end_step: int = 0,
    active_prob_final: float = 0.0,
    independent_per_gate: bool = False,
    park_z: float = PARK_Z,
) -> None:
    """Reset event: put every false gate on its leg, or park it, per the anneal.

    Registered by :func:`attach_false_gates` (collection mode); parameters are
    what it wrote and can be overridden from hydra as
    ``env.events.place_false_gates.params.<name>=...``.

    With ``follow_track`` the poses are interpolated from the real gates'
    CURRENT world poses (``track.data.object_link_pose_w``), so a jittered or
    overridden course carries its false gates with it -- this is why the term
    must run after ``randomize_gates`` / ``gate_overrides``. Without it the
    nominal spawn poses (``default_object_state`` + env origin) are used.

    The anneal coin is drawn fresh at every reset from
    :func:`active_probability` at ``env.common_step_counter``; a parked false
    gate keeps its x/y and drops to ``park_z``, which is far below the ground
    plane and outside any plausible camera frustum (kinematic, no colliders,
    so the teleport is free).

    Args:
        env: The ``ManagerBasedEnv``.
        env_ids: Environments being reset (``None`` = all).
        false_gates_name: Scene key of the false-gate collection.
        track_name: Scene key of the real gate collection.
        leg_index: Per false gate, ``[index_a, index_b]`` into the track collection.
        fractions: Per false gate, its chord fraction.
        yaw_mode: ``"leg"`` or ``"lerp"``.
        follow_track: Interpolate from live real-gate poses (True) or nominal (False).
        active_until_step: See :func:`active_probability`.
        fade_end_step: See :func:`active_probability`.
        active_prob_final: See :func:`active_probability`.
        independent_per_gate: One coin per false gate instead of one per env.
        park_z: Parking height for inactive false gates.
    """
    false_gates = env.scene[false_gates_name]
    device = false_gates.device
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=device)
    n = len(env_ids)
    num_false = false_gates.num_objects
    if len(leg_index) != num_false or len(fractions) != num_false:
        raise ValueError(
            f"{false_gates_name}: {num_false} objects but {len(leg_index)} leg_index / "
            f"{len(fractions)} fractions entries"
        )

    if follow_track:
        poses = false_gate_poses_w(
            env, leg_index, fractions, track_name=track_name, yaw_mode=yaw_mode, env_ids=env_ids
        )
    else:
        # default_object_state is env-local; the write wants world.
        poses = false_gates.data.default_object_state[env_ids, :, :7].clone()
        poses[..., :3] += env.scene.env_origins[env_ids].unsqueeze(1)

    p_active = active_probability(
        getattr(env, "common_step_counter", 0), active_until_step, fade_end_step, active_prob_final
    )
    if p_active < 1.0:
        shape = (n, num_false) if independent_per_gate else (n, 1)
        active = torch.rand(shape, device=poses.device) < p_active
        active = active.expand(n, num_false)
        parked_z = torch.full_like(poses[..., 2], float(park_z))
        poses[..., 2] = torch.where(active, poses[..., 2], parked_z)

    false_gates.write_object_link_pose_to_sim(poses.to(device), env_ids=env_ids)
