# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Procedural race-track generation from gate configuration dictionaries.

Converts a dictionary of gate placements (position + yaw) into an IsaacLab
:class:`RigidObjectCollectionCfg` that can be added to a scene.
"""

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg


def generate_track(track_config: dict | None) -> RigidObjectCollectionCfg:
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

    Returns:
        A :class:`RigidObjectCollectionCfg` with one kinematic gate per entry
        in *track_config*.
    """
    # TODO: Replace hardcoded gate USD path with a configurable asset reference.
    return RigidObjectCollectionCfg(
        rigid_objects={
            f"gate_{gate_id}": RigidObjectCfg(
                prim_path=f"/World/envs/env_.*/Gate_{gate_id}",
                spawn=sim_utils.UsdFileCfg(
                    usd_path="assets/gate/gate.usd",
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
