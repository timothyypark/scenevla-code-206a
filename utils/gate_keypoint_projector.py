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

Typical usage::

    proj = GateKeypointProjector(env)       # one-time init
    result = proj.project(cmd_term, env_id=0)
    # result.pixels_2d  — (8, 2) ndarray of (u, v)
    # result.visible    — (8,) bool, True if in front of cam + inside image
    # result.image_annotated — H×W×3 uint8 with keypoints drawn
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    pass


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


# Default intrinsics for the 1000×1000 fisheye camera when the sensor
# doesn't expose an intrinsic matrix (90° HFOV pinhole fallback).
_DEFAULT_WIDTH = 1000
_DEFAULT_HEIGHT = 1000
_DEFAULT_HFOV_DEG = 90.0


def _pinhole_K(width: int, height: int, hfov_deg: float) -> np.ndarray:
    """Build a 3×3 pinhole intrinsic matrix from resolution and horizontal FOV."""
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


class GateKeypointProjector:
    """Projects gate keypoints from world frame into camera pixel coordinates.

    Reads camera pose and intrinsics from an Isaac Lab ``TiledCamera`` sensor
    at each call so it stays in sync with the simulation.

    Args:
        width: Image width in pixels (used for visibility and fallback K).
        height: Image height in pixels.
        hfov_deg: Horizontal field-of-view in degrees (pinhole fallback).
    """

    def __init__(
        self,
        width: int = _DEFAULT_WIDTH,
        height: int = _DEFAULT_HEIGHT,
        hfov_deg: float = _DEFAULT_HFOV_DEG,
    ):
        self.width = width
        self.height = height
        self._K_fallback = _pinhole_K(width, height, hfov_deg)

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #

    def project(
        self,
        cmd_term,
        camera_pos_w: np.ndarray,
        camera_quat_w: np.ndarray,
        intrinsic_matrix: np.ndarray | None = None,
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
            intrinsic_matrix: Optional 3×3 intrinsic matrix.  If ``None``,
                the default pinhole matrix (from *hfov_deg*) is used.
            env_id: Which environment to read keypoints from.
            image: Optional H×W×3 uint8 RGB image for annotation.
            all_gates: If ``True``, also project keypoints for *every* gate.

        Returns:
            A :class:`ProjectionResult` for the current target gate.
        """
        K = intrinsic_matrix if intrinsic_matrix is not None else self._K_fallback

        kp_w = cmd_term.target_gate_keypoints_w[env_id].detach().cpu().numpy()  # (8, 3)
        gate_idx = int(cmd_term.next_gate_idx[env_id].item())

        R_cw, t_cw = self._extrinsics(camera_pos_w, camera_quat_w)
        pixels, visible, kp_cam, depth = self._project_points(kp_w, K, R_cw, t_cw)
        bbox = self._bbox(pixels, visible)

        annotated = None
        if image is not None:
            annotated = self.draw_keypoints(image.copy(), pixels, visible, gate_idx)

        gate_list: list[dict[str, Any]] = []
        if all_gates:
            all_kp_w = cmd_term.compute_all_gate_keypoints_w().detach().cpu().numpy()  # (G, 8, 3)
            for gi in range(all_kp_w.shape[0]):
                px, vis, _, _ = self._project_points(all_kp_w[gi], K, R_cw, t_cw)
                bb = self._bbox(px, vis)
                if vis.any():
                    gate_list.append({
                        "gate_idx": gi,
                        "pixels_2d": px,
                        "visible": vis,
                        "bbox_xyxy": bb,
                    })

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
                image, f"G{gate_idx}", (cx - 10, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
            )

        return image

    # --------------------------------------------------------------------- #
    # COCO / YOLO annotation helpers
    # --------------------------------------------------------------------- #

    def to_coco_annotation(
        self, result: ProjectionResult, image_id: int, ann_id: int,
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
                keypoints.extend([
                    float(result.pixels_2d[i, 0]),
                    float(result.pixels_2d[i, 1]),
                    2,
                ])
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
        K: np.ndarray,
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

        # OpenGL camera: forward is -Z, so depth is -z
        depth = -p_cam[:, 2]
        in_front = depth > 0.01

        # Pinhole projection: u = fx * X/Z + cx, v = fy * Y/Z + cy
        # In OpenGL frame: X right, Y up, Z backward → project X / (-Z), Y / (-Z)
        z_safe = np.where(in_front, -p_cam[:, 2], -1.0)
        u = K[0, 0] * p_cam[:, 0] / z_safe + K[0, 2]
        v = K[1, 1] * p_cam[:, 1] / z_safe + K[1, 2]

        # For OpenGL: Y is up, but image Y increases downward, so flip v
        # Actually in the standard pinhole model with OpenGL, Y-up means
        # the projected v needs to be flipped: v_pixel = height - v
        v = self.height - v

        pixels = np.stack([u, v], axis=1)

        in_bounds = (
            (u >= 0) & (u < self.width) &
            (v >= 0) & (v < self.height)
        )
        visible = in_front & in_bounds

        return pixels, visible, p_cam, depth

    def _bbox(
        self, pixels: np.ndarray, visible: np.ndarray
    ) -> np.ndarray | None:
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
        return np.array([
            [1 - 2*(y*y + z*z),   2*(x*y - z*w),       2*(x*z + y*w)],
            [2*(x*y + z*w),       1 - 2*(x*x + z*z),   2*(y*z - x*w)],
            [2*(x*z - y*w),       2*(y*z + x*w),        1 - 2*(x*x + y*y)],
        ], dtype=np.float64)
