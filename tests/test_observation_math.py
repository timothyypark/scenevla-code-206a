# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Tests for the virtual body-camera keypoint math behind
``mdp.observations.gate_corners_image``.

The observation term itself needs a ManagerBasedRLEnv; its math lives in
:mod:`drone_racer.utils.gate_keypoint_projector` (``body_camera_rotation`` +
``pinhole_project_norm``) and is exercised here directly: the term computes
body-frame corners, maps them to the camera frame via ``kp_b @ R_bc``, and
projects with ``pinhole_project_norm``.
"""

from __future__ import annotations

import math

import pytest
import torch

from drone_racer.assets.cameras import AIGP_CAMERA
from drone_racer.utils.gate_keypoint_projector import body_camera_rotation, pinhole_project_norm

CAM = AIGP_CAMERA  # fx=fy=320, cx=320, cy=180, 640x360, tilt 20 deg up


def virtual_obs(kp_b, tilt_deg):
    """The exact camera-frame + projection pipeline of the virtual obs term."""
    R_bc = body_camera_rotation(tilt_deg).to(kp_b.dtype)
    return pinhole_project_norm(
        kp_b @ R_bc, CAM.fx, CAM.fy, CAM.cx, CAM.cy, CAM.width, CAM.height
    )


def test_body_camera_rotation_is_a_rotation():
    for tilt in (0.0, 20.0, -7.5):
        R = body_camera_rotation(tilt).double()
        torch.testing.assert_close(R @ R.T, torch.eye(3, dtype=torch.float64))
        assert torch.linalg.det(R).item() == pytest.approx(1.0)


def test_zero_tilt_axes():
    # Untilted: boresight = body +X -> image centre; body +Y (left) -> left
    # in the image (u < 0.5); body +Z (up) -> up in the image (v < 0.5).
    kp_b = torch.tensor([[[4.0, 0.0, 0.0], [4.0, 1.0, 0.0], [4.0, 0.0, 1.0]]])
    obs = virtual_obs(kp_b, tilt_deg=0.0)
    assert obs[0, :, 2].bool().all()
    torch.testing.assert_close(obs[0, 0, :2], torch.tensor([0.5, 0.5]))
    assert obs[0, 1, 0] < 0.5 and obs[0, 1, 1] == pytest.approx(0.5)
    assert obs[0, 2, 1] < 0.5 and obs[0, 2, 0] == pytest.approx(0.5)


def test_tilted_camera_sees_level_gate_below_centre():
    # A gate level with the drone at distance d, camera tilted 20 deg up:
    # the gate centre must appear BELOW the image centre by exactly the tilt.
    tilt = CAM.tilt_deg
    d = 6.0
    obs = virtual_obs(torch.tensor([[[d, 0.0, 0.0]]]), tilt)
    assert obs[0, 0, 2] == 1.0
    u, v = obs[0, 0, 0].item(), obs[0, 0, 1].item()
    assert u == pytest.approx(0.5)
    v_px = v * CAM.height
    elevation = math.degrees(math.atan((v_px - CAM.cy) / CAM.fy))
    assert elevation == pytest.approx(tilt, abs=1e-4)
    assert v_px == pytest.approx(CAM.cy + CAM.fy * math.tan(math.radians(tilt)))


def test_tilt_zero_point_on_boresight():
    # A point 20 deg up from body +X sits exactly on the tilted boresight.
    t = math.radians(CAM.tilt_deg)
    kp_b = torch.tensor([[[math.cos(t), 0.0, math.sin(t)]]]) * 5.0
    obs = virtual_obs(kp_b, CAM.tilt_deg)
    torch.testing.assert_close(obs[0, 0], torch.tensor([0.5, 0.5, 1.0]))


def test_off_centre_principal_point_regression():
    # With cy != height/2 the on-axis point lands at cy/height, NOT at
    # (height - cy)/height as the old v-flip produced.
    fx, fy, cx, cy, w, h = 320.0, 379.75, 320.0, 259.95, 640, 480
    p_cam = torch.tensor([[0.0, 0.0, -3.0]])
    obs = pinhole_project_norm(p_cam, fx, fy, cx, cy, w, h)
    assert obs[0, 1].item() == pytest.approx(cy / h)
    assert obs[0, 1].item() != pytest.approx((h - cy) / h)


def test_behind_camera_invisible_and_clamped():
    # Gate behind the drone: invisible, coordinates finite and in [0, 1].
    obs = virtual_obs(torch.tensor([[[-5.0, 0.0, 0.0], [-5.0, 2.0, 1.0]]]), 20.0)
    assert (obs[..., 2] == 0.0).all()
    assert torch.isfinite(obs).all()
    assert (obs[..., :2] >= 0.0).all() and (obs[..., :2] <= 1.0).all()


def test_behind_camera_clips_to_the_side_it_is_on():
    # A point behind and to the LEFT of the drone (body +y) must clip to the
    # left border, not drift toward the centre -- this is what the real
    # detector does when it clips its quad, and what a policy reading the
    # corner must be able to trust.
    obs = virtual_obs(torch.tensor([[[-5.0, 3.0, 0.0], [-5.0, -3.0, 0.0]]]), 0.0)
    assert obs[0, 0, 0].item() == 0.0
    assert obs[0, 1, 0].item() == 1.0


def test_batched_shapes_and_ranges():
    torch.manual_seed(0)
    kp_b = torch.randn(7, 8, 3) * 5.0  # random keypoints, some behind
    obs = virtual_obs(kp_b, 20.0)
    assert obs.shape == (7, 8, 3)
    assert torch.isfinite(obs).all()
    assert (obs >= 0.0).all() and (obs <= 1.0).all()
    assert set(obs[..., 2].unique().tolist()) <= {0.0, 1.0}
    # Flattened layout used by the observation term.
    assert obs.reshape(7, -1).shape == (7, 24)


def test_per_env_intrinsics_broadcast():
    # Per-env (N, 1) intrinsics must broadcast, so a scene camera's
    # intrinsic_matrices can drive the same projection.
    n = 3
    p_cam = torch.tensor([0.1, -0.2, -2.0]).expand(n, 8, 3)
    fx = torch.full((n, 1), 320.0)
    cy = torch.tensor([[180.0], [200.0], [220.0]])
    obs = pinhole_project_norm(p_cam, fx, fx, torch.full((n, 1), 320.0), cy, 640, 360)
    assert obs.shape == (n, 8, 3)
    v_px = obs[:, 0, 1] * 360.0
    torch.testing.assert_close(v_px, cy.squeeze(1) - 320.0 * (-0.2) / 2.0)
