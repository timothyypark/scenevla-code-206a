# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Project 3-D gate keypoints into camera pixel coordinates.

Provides a self-contained helper class that reads extrinsics and intrinsics
from an Isaac Lab :class:`TiledCamera` sensor and transforms world-frame gate
keypoints into ``(u, v)`` pixel coordinates with visibility flags.

The projector also produces COCO / YOLO compatible annotation dicts and can
draw keypoint overlays on RGB numpy arrays for debugging and data recording.

Also home to the pure projection math (:func:`pinhole_project`,
:func:`pinhole_project_norm`, :func:`body_camera_rotation`) shared with the
MDP observation terms — this module has no Isaac dependencies, so that math
stays unit-testable on CPU.

Typical usage::

    from drone_racer.assets.cameras import A2RL_CAMERA as cam
    proj = GateKeypointProjector(cam.fx, cam.fy, cam.cx, cam.cy, cam.width, cam.height)
    result = proj.project(cmd_term, camera_pos_w, camera_quat_w, env_id=0)
    # result.pixels_2d  — (8, 2) ndarray of (u, v)
    # result.visible    — (8,) bool, True if in front of cam + inside image
    # result.image_annotated — H×W×3 uint8 with keypoints drawn
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class ProjectionResult:
    """Result of projecting gate keypoints into camera space."""

    pixels_2d: np.ndarray
    """(8, 2) array of ``(u, v)`` pixel coordinates.  May be outside image bounds."""

    visible: np.ndarray
    """(8,) boolean array — ``True`` when the point is in front of the camera
    *and* within image boundaries."""

    keypoints_cam: np.ndarray
    """(8, 3) array of keypoints in the camera's local frame (OpenGL: -Z forward)."""

    depth: np.ndarray
    """(8,) positive depth values (distance along camera forward axis)."""

    gate_idx: int = 0
    """Index of the gate these keypoints belong to."""

    image_annotated: np.ndarray | None = None
    """If an RGB image was supplied, the image with keypoints drawn on it."""

    bbox_xyxy: np.ndarray | None = None
    """Tight ``[x1, y1, x2, y2]`` bounding box around *visible* keypoints,
    or ``None`` if fewer than 2 keypoints are visible."""

    all_gates: list[dict[str, Any]] = field(default_factory=list)
    """Per-gate dicts (for all visible gates), each containing ``gate_idx``,
    ``pixels_2d``, ``visible``, ``bbox_xyxy``."""


# Camera / image convention (single source of truth for this repo):
# Isaac/USD render cameras use the OpenGL frame — +X right, +Y up, -Z forward
# — so depth along the boresight is d = -Z_cam.  Image coordinates follow the
# CV convention: u right from the left edge, v DOWN from the top edge.  The CV
# camera frame is the OpenGL frame with Y and Z negated, so substituting into
# the standard pinhole model  u = cx + fx*X/Z,  v = cy + fy*Y/Z  gives
#     u = cx + fx * X_cam / d          v = cy - fy * Y_cam / d.
# (The old form ``v = height - (fy*Y/d + cy)`` equals this only when
# ``cy == height/2`` — wrong for any off-centre principal point, e.g. the
# A2RL camera's cy = 259.95 at height 480.)


def pinhole_project(
    p_cam: torch.Tensor,
    fx,
    fy,
    cx,
    cy,
    width: float,
    height: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project camera-frame points to pixel coordinates (convention above).

    Args:
        p_cam: ``(..., 3)`` points in the OpenGL camera frame.
        fx, fy, cx, cy: Pinhole intrinsics in pixels — floats or tensors
            broadcastable against ``p_cam[..., 0]``.
        width: Image width in pixels (visibility test only).
        height: Image height in pixels (visibility test only).

    Returns:
        ``(u, v, visible)``: pixel coordinates ``(...,)`` and a bool mask that
        is ``True`` for points in front of the camera and inside the image.
        Depth is floored at 1 cm, so a point behind the camera projects far
        outside the frame on the side it actually lies — clamping ``u, v`` then
        puts it on that border, which is what a detector clipping its quad
        reports. ``visible`` is still ``False`` for it.
    """
    depth = -p_cam[..., 2]
    in_front = depth > 0.01
    d_safe = depth.clamp(min=0.01)
    u = fx * p_cam[..., 0] / d_safe + cx
    v = cy - fy * p_cam[..., 1] / d_safe
    visible = in_front & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return u, v, visible


def pinhole_project_norm(
    p_cam: torch.Tensor,
    fx,
    fy,
    cx,
    cy,
    width: float,
    height: float,
    coordinate_limit: float = 1.0,
    angular_fallback_blend: float = 0.0,
) -> torch.Tensor:
    """:func:`pinhole_project` normalised to the observation layout.

    Returns ``(..., 3)`` — ``(u, v, visible)`` per point with ``u, v``
    normalised and clamped to ``[1-limit, limit]`` and ``visible`` as
    ``0.0/1.0``. ``limit=1`` is the detector-compatible image border;
    larger values preserve bounded off-screen bearing for map projections.
    """
    u, v, visible = pinhole_project(p_cam, fx, fy, cx, cy, width, height)
    assert coordinate_limit >= 1.0
    u_norm = (u / width).clamp(1.0 - coordinate_limit, coordinate_limit)
    v_norm = (v / height).clamp(1.0 - coordinate_limit, coordinate_limit)
    assert 0.0 <= angular_fallback_blend <= 1.0
    if angular_fallback_blend > 0.0:
        horizontal = torch.linalg.vector_norm(p_cam[..., (0, 2)], dim=-1)
        angular_u = 0.5 + torch.atan2(p_cam[..., 0], -p_cam[..., 2]) / math.pi
        angular_v = 0.5 - torch.atan2(p_cam[..., 1], horizontal) / math.pi
        fallback_u = torch.lerp(u_norm, angular_u, angular_fallback_blend)
        fallback_v = torch.lerp(v_norm, angular_v, angular_fallback_blend)
        u_norm = torch.where(visible, u_norm, fallback_u)
        v_norm = torch.where(visible, v_norm, fallback_v)
    return torch.stack([u_norm, v_norm, visible.to(u_norm.dtype)], dim=-1)


def body_camera_rotation(tilt_deg: float) -> torch.Tensor:
    """Rotation ``R_bc`` from a body-mounted camera frame to the body frame.

    The camera boresight is the body +X axis pitched up by ``tilt_deg``
    (rotation about body +Y); at zero tilt the camera looks along body +X
    with +Y_cam = body +Z (up) and +X_cam = body -Y (right).  Columns of
    ``R_bc`` are the camera axes expressed in the body frame, so
    ``p_cam = R_bc.T @ p_body`` (batched: ``p_cam = p_body @ R_bc``).

    Returns:
        ``(3, 3)`` float32 tensor.
    """
    t = math.radians(tilt_deg)
    c, s = math.cos(t), math.sin(t)
    return torch.tensor(
        [[0.0, -s, -c], [-1.0, 0.0, 0.0], [0.0, c, -s]],
        dtype=torch.float32,
    )


class GateKeypointProjector:
    """Projects gate keypoints from world frame into camera pixel coordinates.

    All intrinsics are explicit and fixed at construction — pass the values
    of the actual camera (see ``assets/cameras.py``).

    Args:
        fx, fy: Focal lengths in pixels.
        cx, cy: Principal point in pixels.
        width: Image width in pixels.
        height: Image height in pixels.
    """

    def __init__(
        self, fx: float, fy: float, cx: float, cy: float, width: int, height: int
    ):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #

    def project(
        self,
        cmd_term,
        camera_pos_w: np.ndarray,
        camera_quat_w: np.ndarray,
        env_id: int = 0,
        image: np.ndarray | None = None,
        all_gates: bool = False,
    ) -> ProjectionResult:
        """Project the current target gate's keypoints into pixel space.

        Args:
            cmd_term: A :class:`GateTargetingCommand` instance.
            camera_pos_w: Camera world-frame position ``(3,)``.
            camera_quat_w: Camera world-frame quaternion ``(4,)`` as
                ``[w, x, y, z]``.
            env_id: Which environment to read keypoints from.
            image: Optional H×W×3 uint8 RGB image for annotation.
            all_gates: If ``True``, also project keypoints for *every* gate.

        Returns:
            A :class:`ProjectionResult` for the current target gate.
        """
        kp_w = cmd_term.target_gate_keypoints_w[env_id].detach().cpu().numpy()  # (8, 3)
        gate_idx = int(cmd_term.next_gate_idx[env_id].item())

        R_cw, t_cw = self._extrinsics(camera_pos_w, camera_quat_w)
        pixels, visible, kp_cam, depth = self._project_points(kp_w, R_cw, t_cw)
        bbox = self._bbox(pixels, visible)

        annotated = None
        if image is not None:
            annotated = self.draw_keypoints(image.copy(), pixels, visible, gate_idx)

        gate_list: list[dict[str, Any]] = []
        if all_gates:
            all_kp_w = (
                cmd_term.compute_all_gate_keypoints_w().detach().cpu().numpy()
            )  # (G, 8, 3)
            for gi in range(all_kp_w.shape[0]):
                px, vis, _, _ = self._project_points(all_kp_w[gi], R_cw, t_cw)
                bb = self._bbox(px, vis)
                if vis.any():
                    gate_list.append(
                        {
                            "gate_idx": gi,
                            "pixels_2d": px,
                            "visible": vis,
                            "bbox_xyxy": bb,
                        }
                    )

        return ProjectionResult(
            pixels_2d=pixels,
            visible=visible,
            keypoints_cam=kp_cam,
            depth=depth,
            gate_idx=gate_idx,
            image_annotated=annotated,
            bbox_xyxy=bbox,
            all_gates=gate_list,
        )

    # --------------------------------------------------------------------- #
    # Drawing helpers
    # --------------------------------------------------------------------- #

    @staticmethod
    def draw_keypoints(
        image: np.ndarray,
        pixels: np.ndarray,
        visible: np.ndarray,
        gate_idx: int | None = None,
        inner_color: tuple = (0, 255, 0),
        outer_color: tuple = (255, 128, 0),
        radius: int = 6,
        thickness: int = 2,
    ) -> np.ndarray:
        """Draw keypoints and connecting edges on an image.

        Args:
            image: H×W×3 uint8 array (modified in-place and returned).
            pixels: (8, 2) pixel coordinates.
            visible: (8,) boolean visibility mask.
            gate_idx: Optional gate index to label.
            inner_color: BGR color for inner corners.
            outer_color: BGR color for outer corners.
            radius: Circle radius in pixels.
            thickness: Line thickness for edges.

        Returns:
            The annotated image.
        """
        import cv2

        inner_edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        outer_edges = [(4, 5), (5, 6), (6, 7), (7, 4)]

        def _draw_edges(edges, color):
            for a, b in edges:
                if visible[a] and visible[b]:
                    pa = (int(pixels[a, 0]), int(pixels[a, 1]))
                    pb = (int(pixels[b, 0]), int(pixels[b, 1]))
                    cv2.line(image, pa, pb, color, thickness)

        _draw_edges(inner_edges, inner_color)
        _draw_edges(outer_edges, outer_color)

        for i in range(8):
            if not visible[i]:
                continue
            color = inner_color if i < 4 else outer_color
            pt = (int(pixels[i, 0]), int(pixels[i, 1]))
            cv2.circle(image, pt, radius, color, -1)
            cv2.circle(image, pt, radius, (255, 255, 255), 1)

        if gate_idx is not None and visible.any():
            cx = int(np.mean(pixels[visible, 0]))
            cy = int(np.mean(pixels[visible, 1])) - radius - 8
            cv2.putText(
                image,
                f"G{gate_idx}",
                (cx - 10, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        return image

    # --------------------------------------------------------------------- #
    # COCO / YOLO annotation helpers
    # --------------------------------------------------------------------- #

    def to_coco_annotation(
        self,
        result: ProjectionResult,
        image_id: int,
        ann_id: int,
    ) -> dict:
        """Convert a projection result to a COCO-keypoints annotation dict.

        Keypoint format: ``[x, y, v]`` where ``v`` is 0 (not labeled),
        1 (labeled but occluded), or 2 (labeled and visible).

        Returns:
            A dict compatible with COCO keypoint annotation format.
        """
        keypoints = []
        num_visible = 0
        for i in range(8):
            if result.visible[i]:
                keypoints.extend(
                    [
                        float(result.pixels_2d[i, 0]),
                        float(result.pixels_2d[i, 1]),
                        2,
                    ]
                )
                num_visible += 1
            else:
                keypoints.extend([0.0, 0.0, 0])

        bbox = [0.0, 0.0, 0.0, 0.0]
        if result.bbox_xyxy is not None:
            x1, y1, x2, y2 = result.bbox_xyxy
            bbox = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]

        return {
            "id": ann_id,
            "image_id": image_id,
            "category_id": 1,
            "keypoints": keypoints,
            "num_keypoints": num_visible,
            "bbox": bbox,
            "area": bbox[2] * bbox[3],
            "iscrowd": 0,
            "gate_idx": result.gate_idx,
        }

    def to_yolo_keypoint_line(self, result: ProjectionResult, class_id: int = 0) -> str:
        """Convert a projection result to a single YOLO-pose format line.

        Format: ``<class> <cx> <cy> <w> <h> <x1> <y1> <v1> ... <x8> <y8> <v8>``
        where all coordinates are normalized to ``[0, 1]``.

        Returns:
            A single annotation line, or empty string if no keypoints visible.
        """
        if result.bbox_xyxy is None or not result.visible.any():
            return ""
        x1, y1, x2, y2 = result.bbox_xyxy
        cx = (x1 + x2) / 2.0 / self.width
        cy = (y1 + y2) / 2.0 / self.height
        w = (x2 - x1) / self.width
        h = (y2 - y1) / self.height

        parts = [f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"]
        for i in range(8):
            if result.visible[i]:
                nx = result.pixels_2d[i, 0] / self.width
                ny = result.pixels_2d[i, 1] / self.height
                parts.append(f"{nx:.6f} {ny:.6f} 2")
            else:
                parts.append("0 0 0")
        return " ".join(parts)

    # --------------------------------------------------------------------- #
    # Internal
    # --------------------------------------------------------------------- #

    def _extrinsics(
        self, cam_pos_w: np.ndarray, cam_quat_w: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute the world-to-camera rotation and translation.

        Isaac Sim cameras use OpenGL convention: camera looks along -Z, +Y up.
        The returned ``R_cw, t_cw`` transform a world point ``p_w`` into the
        camera frame via ``p_cam = R_cw @ p_w + t_cw``.
        """
        R_wc = self._quat_to_rotmat(cam_quat_w)  # world-from-camera
        R_cw = R_wc.T
        t_cw = -R_cw @ cam_pos_w
        return R_cw, t_cw

    def _project_points(
        self,
        points_w: np.ndarray,
        R_cw: np.ndarray,
        t_cw: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project world-frame 3D points to 2D pixel coordinates.

        Returns:
            ``(pixels, visible, points_cam, depth)`` where:
            - ``pixels`` is ``(N, 2)`` of ``(u, v)``
            - ``visible`` is ``(N,)`` bool
            - ``points_cam`` is ``(N, 3)`` in camera frame
            - ``depth`` is ``(N,)`` positive depth along camera -Z
        """
        p_cam = (R_cw @ points_w.T).T + t_cw  # (N, 3)
        u, v, visible = pinhole_project(
            torch.from_numpy(p_cam),
            self.fx,
            self.fy,
            self.cx,
            self.cy,
            self.width,
            self.height,
        )
        pixels = np.stack([u.numpy(), v.numpy()], axis=1)
        return pixels, visible.numpy(), p_cam, -p_cam[:, 2]

    def _bbox(self, pixels: np.ndarray, visible: np.ndarray) -> np.ndarray | None:
        """Compute axis-aligned bounding box from visible keypoints."""
        if visible.sum() < 2:
            return None
        vis_pts = pixels[visible]
        x1, y1 = vis_pts.min(axis=0)
        x2, y2 = vis_pts.max(axis=0)
        pad = 5.0
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(self.width, x2 + pad)
        y2 = min(self.height, y2 + pad)
        return np.array([x1, y1, x2, y2])

    @staticmethod
    def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
        """Convert ``[w, x, y, z]`` quaternion to a 3×3 rotation matrix."""
        w, x, y, z = q[0], q[1], q[2], q[3]
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
