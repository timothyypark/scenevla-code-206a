# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Front-camera specifications for the supported vehicles.

Single source of truth for camera intrinsics and mount tilt, consumed by
keypoint projection, rendered-camera configs, and deployment tooling.

* ``A2RL_CAMERA`` — legacy A2RL fisheye calibration, taken verbatim from
  rohan's ``drone_racer_a2rl_cfg_v6.py`` (isaac_drone_racer_public @ f1203e0):
  640x480, off-centre principal point, mounted untilted at body (0.14, 0, 0.05).
* ``AIGP_CAMERA`` — the AIGP Q2 deployment contract (VADR-TS-003; tilt
  confirmed 20 deg on 2026-07-21 in perception-model-training
  ``configs/gate_aigp.yaml``): 640x360 ideal pinhole, centred principal
  point, no distortion, boresight 20 deg up from body +x.
"""

from __future__ import annotations

import math
import os

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    """Pinhole intrinsics (pixels) plus boresight pitch above body +x (deg)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    tilt_deg: float

    @property
    def K(self) -> np.ndarray:
        """3x3 intrinsic matrix."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]]
        )


A2RL_CAMERA = CameraSpec(
    fx=286.1049216472548,
    fy=379.74681979953806,
    cx=298.6928654543223,
    cy=259.9514882177658,
    width=640,
    height=480,
    tilt_deg=0.0,
)

# AIGP_CAM_HFOV_DEG sets the horizontal field of view (default 90 deg, the Q2 sim camera). The physical qualifier's
# camera is 75 deg HFOV at 16:9 (VADR-TS-005); the rendered camera's aperture follows fx (q2_live_perception).
# AIGP_CAM_TILT_DEG sets the up-tilt (default 20 deg); the rendered camera's mount rotation follows it.
_AIGP_HFOV_DEG = float(os.environ.get("AIGP_CAM_HFOV_DEG", "90"))
_AIGP_F = 320.0 if _AIGP_HFOV_DEG == 90.0 else 320.0 / math.tan(math.radians(_AIGP_HFOV_DEG) / 2.0)

AIGP_CAMERA = CameraSpec(
    fx=_AIGP_F,
    fy=_AIGP_F,
    cx=320.0,
    cy=180.0,
    width=640,
    height=360,
    tilt_deg=float(os.environ.get("AIGP_CAM_TILT_DEG", "20")),
)
