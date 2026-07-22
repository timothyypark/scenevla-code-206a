# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Tests for :mod:`drone_racer.utils.gate_keypoint_projector` (pure numpy/torch, no Isaac).

Frame conventions under test: Isaac/USD cameras use the OpenGL frame
(+X right, +Y up, -Z forward; depth = -Z_cam), image v runs DOWN from the
top edge, so v = cy - fy*Y/depth.  The A2RL camera's off-centre principal
point (cy = 259.95 at height 480) makes the old ``v = height - (fy*Y/d + cy)``
form observably wrong — several tests below are regressions for that.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from drone_racer.assets.cameras import A2RL_CAMERA
from drone_racer.utils.gate_keypoint_projector import GateKeypointProjector, pinhole_project

CAM = A2RL_CAMERA  # fx=286.10, fy=379.75, cx=298.69, cy=259.95, 640x480


def project_one(p_cam):
    u, v, vis = pinhole_project(
        torch.tensor([p_cam], dtype=torch.float64),
        CAM.fx, CAM.fy, CAM.cx, CAM.cy, CAM.width, CAM.height,
    )
    return u.item(), v.item(), bool(vis.item())


def test_optical_axis_hits_principal_point():
    # Regression for the v-flip: the old formula gave v = height - cy = 220.05.
    u, v, vis = project_one([0.0, 0.0, -3.0])
    assert vis
    assert u == pytest.approx(CAM.cx)
    assert v == pytest.approx(CAM.cy)


def test_point_above_axis_appears_above_principal_point():
    # +Y_cam is up; image v grows downward, so v must DECREASE from cy.
    u, v, vis = project_one([0.0, 0.5, -2.0])
    assert vis
    assert u == pytest.approx(CAM.cx)
    assert v == pytest.approx(CAM.cy - CAM.fy * 0.5 / 2.0)


def test_point_right_of_axis_appears_right():
    u, v, vis = project_one([0.5, 0.0, -2.0])
    assert vis
    assert u == pytest.approx(CAM.cx + CAM.fx * 0.5 / 2.0)
    assert v == pytest.approx(CAM.cy)


def test_behind_camera_is_invisible():
    u, v, vis = project_one([0.0, 0.0, 2.0])
    assert not vis
    assert math.isfinite(u) and math.isfinite(v)


def test_outside_image_is_invisible():
    # Well in front but far off to the side.
    _, _, vis = project_one([100.0, 0.0, -1.0])
    assert not vis


class FakeCmdTerm:
    """Duck-typed stand-in for GateTargetingCommand."""

    def __init__(self, kp_w):
        self.target_gate_keypoints_w = torch.tensor([kp_w], dtype=torch.float64)
        self.next_gate_idx = torch.tensor([3])

    def compute_all_gate_keypoints_w(self):
        return self.target_gate_keypoints_w


def make_projector():
    return GateKeypointProjector(
        fx=CAM.fx, fy=CAM.fy, cx=CAM.cx, cy=CAM.cy,
        width=CAM.width, height=CAM.height,
    )


def test_project_identity_pose():
    # Camera at (0,0,5) with identity orientation looks along world -Z;
    # keypoints in the z=0 plane are at depth 5.
    kp = [[x, y, 0.0] for x, y in [
        (-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3),
        (-0.6, -0.6), (0.6, -0.6), (0.6, 0.6), (-0.6, 0.6),
    ]]
    result = make_projector().project(
        FakeCmdTerm(kp),
        camera_pos_w=np.array([0.0, 0.0, 5.0]),
        camera_quat_w=np.array([1.0, 0.0, 0.0, 0.0]),
    )
    assert result.gate_idx == 3
    assert result.visible.all()
    np.testing.assert_allclose(result.depth, 5.0, atol=1e-9)
    for (x, y, _), (u, v) in zip(kp, result.pixels_2d):
        assert u == pytest.approx(CAM.cx + CAM.fx * x / 5.0)
        assert v == pytest.approx(CAM.cy - CAM.fy * y / 5.0)
    assert result.bbox_xyxy is not None


def test_project_yawed_camera_extrinsics():
    # Camera yawed +90 deg about world Z (quat [cos45, 0, 0, sin45]):
    # camera axes in world are X_cam=+Y_w, Y_cam=-X_w, Z_cam=+Z_w (still
    # looking along world -Z). World +Y maps to camera +X (right), and
    # world +X maps to camera -Y (down in the image).
    s = math.sqrt(0.5)
    kp = [[0.0, 0.0, -4.0]] * 4 + [[1.0, 0.0, -4.0]] * 4
    result = make_projector().project(
        FakeCmdTerm(kp),
        camera_pos_w=np.zeros(3),
        camera_quat_w=np.array([s, 0.0, 0.0, s]),
    )
    assert result.visible.all()
    # On-axis point stays at the principal point.
    np.testing.assert_allclose(result.pixels_2d[0], [CAM.cx, CAM.cy], atol=1e-6)
    # World +X offset -> Y_cam = -1 -> below the principal point.
    assert result.pixels_2d[4][0] == pytest.approx(CAM.cx, abs=1e-6)
    assert result.pixels_2d[4][1] == pytest.approx(CAM.cy + CAM.fy / 4.0)


def test_project_marks_behind_camera_invisible():
    kp = [[0.0, 0.0, 10.0]] * 8  # behind a camera at origin looking along -Z
    result = make_projector().project(
        FakeCmdTerm(kp),
        camera_pos_w=np.zeros(3),
        camera_quat_w=np.array([1.0, 0.0, 0.0, 0.0]),
    )
    assert not result.visible.any()
    assert result.bbox_xyxy is None
