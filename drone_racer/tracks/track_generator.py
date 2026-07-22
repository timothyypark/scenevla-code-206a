# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Procedural race-track generation from gate configuration dictionaries or YAML files.

Converts a dictionary of gate placements (position + yaw) into an IsaacLab
:class:`RigidObjectCollectionCfg` that can be added to a scene.  Track layouts
can be defined inline (Python dicts) or loaded from standalone YAML files via
:func:`load_track_from_yaml`.
"""

from __future__ import annotations

import math
import os
from typing import Any

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import torch
import yaml
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg

# Gate USD paths (``assets/gate/*.usd``) are resolved relative to the
# ``drone_racer`` package directory unless absolute.
PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GATE_USD_PATH = "assets/gate/gate.usd"


def gate_yaw_transform(raw_yaw: float, offset: float) -> float:
    """Apply a yaw rotation offset to a raw gate yaw angle.

    Args:
        raw_yaw: The base yaw angle in radians.
        offset: Additive offset in radians (e.g. +pi/2 or -pi/2).

    Returns:
        Transformed yaw angle in radians.
    """
    return raw_yaw + offset


def load_track_from_yaml(yaml_path: str) -> dict[str, Any]:
    """Load a track layout from a YAML file and return a processed config dict.

    The YAML file may contain:

    * ``gates`` — mapping of gate IDs to ``{pos: [x,y,z], yaw: float}``
    * ``origin_offset`` — optional ``[ox, oy]`` subtracted from each gate's
      x/y position (for origin-centering absolute A2RL coordinates)
    * ``gate_yaw_offset`` — optional float added to every gate's yaw value
    * ``robot_init_pos`` — ``[x, y, z]`` initial position for the robot
    * ``gate_usd_path`` — optional override for the gate asset path
    * ``episode_length_s`` — optional per-track episode length override
    * ``gate_size`` — optional per-track gate pass-detection size override
    * ``gate_inner_half_width`` / ``gate_inner_half_height`` — optional inner
      opening dimensions for keypoint computation
    * ``gate_outer_half_width`` / ``gate_outer_half_height`` — optional outer
      frame dimensions for keypoint computation

    Args:
        yaml_path: Absolute or relative path to the YAML track definition.

    Returns:
        Dictionary with keys:
            ``track_config``: dict suitable for :func:`generate_track`
            ``robot_init_pos``: tuple ``(x, y, z)``
            ``gate_usd_path``: str (asset path)
            ``name``: str (human-readable track name)
            ``episode_length_s``: float | None
            ``gate_size``: float | None
    """
    with open(yaml_path) as f:
        raw = yaml.safe_load(f)

    origin_offset = raw.get("origin_offset", [0.0, 0.0])
    yaw_offset = raw.get("gate_yaw_offset", 0.0)
    gate_usd = raw.get("gate_usd_path", DEFAULT_GATE_USD_PATH)

    track_config: dict[str, dict] = {}
    for gate_id, gate_def in raw["gates"].items():
        pos = list(gate_def["pos"])
        pos[0] -= origin_offset[0]
        pos[1] -= origin_offset[1]
        yaw = gate_yaw_transform(gate_def["yaw"], yaw_offset)
        track_config[str(gate_id)] = {"pos": tuple(pos), "yaw": yaw}

    robot_init_pos = tuple(raw.get("robot_init_pos", [0.0, 0.0, 0.0]))

    gate_geometry = {}
    for key in (
        "gate_inner_half_width",
        "gate_inner_half_height",
        "gate_outer_half_width",
        "gate_outer_half_height",
    ):
        val = raw.get(key)
        if val is not None:
            gate_geometry[key] = float(val)

    return {
        "track_config": track_config,
        "robot_init_pos": robot_init_pos,
        "gate_usd_path": gate_usd,
        "name": raw.get("name", os.path.basename(yaml_path)),
        "episode_length_s": raw.get("episode_length_s"),
        "gate_size": raw.get("gate_size"),
        "gate_geometry": gate_geometry,
    }


def generate_track(
    track_config: dict | None,
    gate_usd_path: str = DEFAULT_GATE_USD_PATH,
) -> RigidObjectCollectionCfg:
    """Build a collection of gate rigid objects from a track layout.

    Each entry in *track_config* describes a single gate with its world-frame
    position and yaw angle. The function produces one
    :class:`RigidObjectCfg` per gate, assembled into a
    :class:`RigidObjectCollectionCfg`.

    Args:
        track_config: Mapping of ``gate_id`` to a dict containing:
            * ``"pos"`` — ``(x, y, z)`` world position of the gate.
            * ``"yaw"`` — Scalar yaw angle (radians) about the Z-axis.
            If ``None``, behaviour is undefined (caller must supply a valid
            config).
        gate_usd_path: Path to the gate USD asset file; relative paths are
            resolved against the ``drone_racer`` package directory.

    Returns:
        A :class:`RigidObjectCollectionCfg` with one kinematic gate per entry
        in *track_config*.
    """
    if not os.path.isabs(gate_usd_path):
        gate_usd_path = os.path.join(PACKAGE_DIR, gate_usd_path)
    return RigidObjectCollectionCfg(
        rigid_objects={
            f"gate_{gate_id}": RigidObjectCfg(
                prim_path=f"/World/envs/env_.*/Gate_{gate_id}",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=gate_usd_path,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        kinematic_enabled=True,
                        disable_gravity=True,
                    ),
                    scale=(1.0, 1.0, 1.0),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=gate_config["pos"],
                    rot=math_utils.quat_from_euler_xyz(
                        torch.tensor(0.0), torch.tensor(0.0), torch.tensor(gate_config["yaw"])
                    ).tolist(),
                ),
            )
            for gate_id, gate_config in track_config.items()
        }
    )


def generate_procedural_track(
    num_gates: int = 6,
    start_pos: tuple[float, float, float] = (0.0, 0.0, 2.0),
    start_yaw: float = -math.pi / 2,
    spacing_range: tuple[float, float] = (18.0, 30.0),
    turn_range: tuple[float, float] = (0.0, 0.6),
    pitch_range: tuple[float, float] = (-0.25, 0.25),
    z_floor: float = 1.0,
    z_ceiling: float = 40.0,
    spawn_back_distance: float = 23.0,
    seed: int | None = None,
    name: str = "procedural",
) -> dict[str, Any]:
    """Procedurally generate a flyable, winding/descending race track.

    Walks gate-to-gate from ``start_pos`` along a heading that turns by a
    bounded random amount each leg (``turn_range``, random sign) and climbs/
    descends by a bounded pitch (``pitch_range``), spacing gates by a random
    distance in ``spacing_range``. Each gate faces along the local travel
    heading (``yaw`` = heading), so gate-local +x is the through-axis — matching
    the pass detector. Heights are clamped to ``[z_floor, z_ceiling]``.

    Bounds default to the Q1 envelope (~18-30 m legs, ≤0.6 rad turns) so the
    course stays within the CTBR plant's reach. Widen via the training
    curriculum. Returns the same structure as :func:`load_track_from_yaml`.

    Args:
        num_gates: Number of gates on the course.
        seed: RNG seed for reproducibility (None → nondeterministic).

    Returns:
        Dict with ``track_config`` (``{id: {pos, yaw}}``), ``robot_init_pos``,
        ``name``, and passthrough geometry keys (None → use env defaults).
    """
    import numpy as np

    rng = np.random.RandomState(seed)
    track_config: dict[str, dict[str, Any]] = {}

    x, y, z = start_pos
    heading = start_yaw
    for i in range(num_gates):
        if i > 0:
            heading += rng.uniform(*turn_range) * rng.choice([-1.0, 1.0])
            dist = rng.uniform(*spacing_range)
            pitch = rng.uniform(*pitch_range)
            x += dist * math.cos(heading)
            y += dist * math.sin(heading)
            z = float(np.clip(z + dist * math.sin(pitch), z_floor, z_ceiling))
        track_config[str(i + 1)] = {"pos": (float(x), float(y), float(z)), "yaw": float(heading)}

    # Robot spawns spawn_back_distance behind gate 1 along -heading.
    g1 = track_config["1"]
    bx = g1["pos"][0] - spawn_back_distance * math.cos(start_yaw)
    by = g1["pos"][1] - spawn_back_distance * math.sin(start_yaw)
    robot_init_pos = (float(bx), float(by), float(g1["pos"][2]))

    return {
        "track_config": track_config,
        "robot_init_pos": robot_init_pos,
        "gate_usd_path": DEFAULT_GATE_USD_PATH,
        "name": name,
        "episode_length_s": None,
        "gate_size": None,
        "gate_geometry": {},
    }


def save_track_to_yaml(meta: dict[str, Any], yaml_path: str) -> None:
    """Persist a generated track (from :func:`generate_procedural_track`) to YAML.

    Writes the ``gates`` mapping and ``robot_init_pos`` in the schema
    :func:`load_track_from_yaml` reads back (yaw already baked in, so no
    ``gate_yaw_offset``).
    """
    gates = {gid: {"pos": list(g["pos"]), "yaw": g["yaw"]} for gid, g in meta["track_config"].items()}
    out = {"name": meta.get("name", "procedural"), "gates": gates, "robot_init_pos": list(meta["robot_init_pos"])}
    os.makedirs(os.path.dirname(os.path.abspath(yaml_path)), exist_ok=True)
    with open(yaml_path, "w") as f:
        yaml.safe_dump(out, f, sort_keys=False)


def generate_track_from_yaml(yaml_path: str) -> tuple[RigidObjectCollectionCfg, dict[str, Any]]:
    """Load a YAML track file and generate the corresponding scene config.

    Convenience wrapper combining :func:`load_track_from_yaml` and
    :func:`generate_track`.

    Args:
        yaml_path: Path to the YAML track definition.

    Returns:
        Tuple of ``(track_cfg, metadata)`` where ``track_cfg`` is the
        :class:`RigidObjectCollectionCfg` and ``metadata`` is the full
        dict returned by :func:`load_track_from_yaml`.
    """
    meta = load_track_from_yaml(yaml_path)
    track_cfg = generate_track(meta["track_config"], meta["gate_usd_path"])
    return track_cfg, meta


TRACKS_DIR = os.path.dirname(__file__)


def build_scene_cfg(track_yaml: str) -> tuple:
    """Load a track YAML from this package's tracks/ directory.

    Returns ``(track_collection_cfg, robot_init_pos_tuple, metadata_dict)`` —
    the pieces every scene config needs, with per-track overrides
    (``episode_length_s``, ``gate_size``, gate geometry) in the metadata.
    """
    track_cfg, meta = generate_track_from_yaml(os.path.join(TRACKS_DIR, track_yaml))
    return track_cfg, tuple(meta["robot_init_pos"]), meta
