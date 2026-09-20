# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Race-track scene construction from gate configuration dictionaries or YAML files.

Converts a dictionary of gate placements (position + yaw) into an IsaacLab
:class:`RigidObjectCollectionCfg` that can be added to a scene.  Track layouts
can be defined inline (Python dicts) or loaded from standalone YAML files via
:func:`load_track_from_yaml`.

This builds the SCENE -- how many gates there are, which asset they use, where
they start. Where the gates go at run time is a separate question: courses
sampled from the eleven-lap leg statistics live in
:mod:`drone_racer.tracks.procedural` and are written into the collection
built here at every reset.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import torch
import yaml
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg

# Gate USD paths (``assets/gate/*.usd``) are resolved relative to the
# ``drone_racer`` package directory unless absolute.
PACKAGE_DIR = Path(__file__).resolve().parents[1]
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
    with Path(yaml_path).open() as f:
        raw = yaml.safe_load(f)

    origin_offset = raw.get("origin_offset", [0.0, 0.0])
    yaw_offset = raw.get("gate_yaw_offset", 0.0)
    gate_usd = raw.get("gate_usd_path", DEFAULT_GATE_USD_PATH)

    track_config: dict[str, dict] = {}
    seen = set()
    for gate_id, gate_def in raw["gates"].items():
        pos = list(gate_def["pos"])
        pos[0] -= origin_offset[0]
        pos[1] -= origin_offset[1]
        yaw = gate_yaw_transform(gate_def["yaw"], yaw_offset)
        track_config[str(gate_id)] = {"pos": tuple(pos), "yaw": yaw}
        physical_pose = (*pos, yaw)
        if physical_pose in seen or not gate_def.get("visible", True):
            track_config[str(gate_id)]["visible"] = False
        if not gate_def.get("virtual", False):
            seen.add(physical_pose)
        if gate_def.get("virtual"):
            # Carry the flag through: generate_track spawns virtual entries invisible and without
            # colliders. Dropping it here made every virtual waypoint a solid, visible gate.
            track_config[str(gate_id)]["virtual"] = True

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
        "name": raw.get("name", Path(yaml_path).name),
        "episode_length_s": raw.get("episode_length_s"),
        "gate_size": raw.get("gate_size"),
        "gate_geometry": gate_geometry,
    }


def generate_track(
    track_config: dict | None,
    gate_usd_path: str = DEFAULT_GATE_USD_PATH,
    semantic_tags: Sequence[tuple[str, str]] = (("class", "gate"),),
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
        semantic_tags: Labels attached to rendered physical gates for segmentation.
            Entries marked virtual or not visible have no rendering or collision.

    Returns:
        A :class:`RigidObjectCollectionCfg` with one kinematic gate per entry
        in *track_config*.
    """
    gate_usd_path = str(PACKAGE_DIR / gate_usd_path)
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
                    # ``virtual: true`` track entries are training waypoints, not
                    # hardware: invisible (no camera/detector sees them) and with no
                    # colliders (no phantom frames to crash into). They still
                    # exist as command targets, so pass credit works unchanged.
                    collision_props=(
                        sim_utils.CollisionPropertiesCfg(collision_enabled=False)
                        if gate_config.get("virtual", False)
                        or not gate_config.get("visible", True)
                        else None
                    ),
                    visible=not gate_config.get("virtual", False)
                    and gate_config.get("visible", True),
                    semantic_tags=list(semantic_tags),
                    scale=(1.0, 1.0, 1.0),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=gate_config["pos"],
                    rot=math_utils.quat_from_euler_xyz(
                        torch.tensor(0.0),
                        torch.tensor(0.0),
                        torch.tensor(gate_config["yaw"]),
                    ).tolist(),
                ),
            )
            for gate_id, gate_config in track_config.items()
        }
    )


def generate_track_from_yaml(
    yaml_path: str,
) -> tuple[RigidObjectCollectionCfg, dict[str, Any]]:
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


TRACKS_DIR = Path(__file__).parent


def build_scene_cfg(track_yaml: str) -> tuple:
    """Load a track YAML from this package's tracks/ directory.

    Returns ``(track_collection_cfg, robot_init_pos_tuple, metadata_dict)`` —
    the pieces every scene config needs, with per-track overrides
    (``episode_length_s``, ``gate_size``, gate geometry) in the metadata.
    """
    track_cfg, meta = generate_track_from_yaml(str(TRACKS_DIR / track_yaml))
    return track_cfg, tuple(meta["robot_init_pos"]), meta
