# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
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

import os
from typing import Any

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import torch
import yaml
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg

DEFAULT_GATE_USD_PATH = "assets/gate/gate_rebuilt_v2.usd"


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
    semantic_tags: list[tuple[str, str]] = [("class", "gate")],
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
            * ``"visible"`` — Optional bool (default ``True``). When ``False``
              the gate mesh is hidden via near-zero scale while its pose is
              still tracked (useful for invisible waypoints).
            If ``None``, behaviour is undefined (caller must supply a valid
            config).
        gate_usd_path: Path to the gate USD asset file.
        semantic_tags: Optional list of ``(class, label)`` tuples passed to
            ``UsdFileCfg`` for segmentation-based gate detection (e.g.,
            ``[("class", "gate")]``). Defaults to ``None`` (no tags).

    Returns:
        A :class:`RigidObjectCollectionCfg` with one kinematic gate per entry
        in *track_config*.
    """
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
                    # invisible gates use near-zero scale so the mesh disappears
                    # but the RigidObject position/orientation is still tracked
                    scale=(1.0, 1.0, 1.0) if gate_config.get("visible", True) else (1e-4, 1e-4, 1e-4),
                    semantic_tags=semantic_tags,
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
