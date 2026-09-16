# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""GateNet (gate-frame segmentation, ONNX) as a live gate-corner source.

Rohan's GateNet (U-Net, 384x384 RGB in, sigmoid frame mask out; 94% IoU on held-out Isaac AIGP frames) segments the
gate FRAME. Every hole in a frame blob is a gate opening, so the four corners of the hole's contour are the inner
corners the PnP fix needs, and the stacked double gate, one blob with two holes, yields two separate openings, which
the YOLO-pose detector merges into one tall gate (0.4-0.8 m fix error on the physical course's G0).

:class:`GateNetLiveDetector` has the same contract as ``LiveGateDetector.detect_all``: a list with one ``(n, 4, 2)``
float32 tensor of corner pixels per frame, in Isaac gate-local order. The ONNX graph is run through ``onnx2torch`` so
it lives on the simulator's GPU (16 frames in ~8 ms at fp16 on a 4090); the contour work is OpenCV on the CPU.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

GATENET_INPUT_HW = (384, 384)


def canon(c: np.ndarray) -> np.ndarray:
    """Image order TL, TR, BR, BL by angle about the centroid (image v down)."""
    c = np.asarray(c, dtype=np.float64)
    ctr = c.mean(0)
    ang = np.arctan2(c[:, 1] - ctr[1], c[:, 0] - ctr[0])
    return c[np.argsort(ang)]


def _refine_quad(contour: np.ndarray, approx: np.ndarray):
    """Sub-pixel corners: a line fitted to the contour points between consecutive polygon vertices, neighbours intersected."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    vidx = sorted(int(np.argmin(np.linalg.norm(pts - v, axis=1))) for v in approx)
    lines = []
    for a in range(4):
        i0, i1 = vidx[a], vidx[(a + 1) % 4]
        seg = pts[i0:i1 + 1] if i1 >= i0 else np.concatenate([pts[i0:], pts[:i1 + 1]])
        if len(seg) > 4:
            seg = seg[1:-1]                                   # not the vertex pixels themselves (rounded corners)
        if len(seg) < 2:
            return None
        vx, vy, x0, y0 = cv2.fitLine(seg.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        lines.append((float(vx), float(vy), float(x0), float(y0)))
    out = []
    for a in range(4):
        vx1, vy1, x1, y1 = lines[(a - 1) % 4]
        vx2, vy2, x2, y2 = lines[a]
        den = vx1 * vy2 - vy1 * vx2
        if abs(den) < 1e-9:
            return None
        t = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / den
        out.append([x1 + t * vx1, y1 + t * vy1])
    out = np.array(out)
    if np.linalg.norm(canon(out) - canon(approx), axis=1).max() > 6.0:
        return None                                           # the fit wandered off the polygon: keep the polygon
    return out


def gatenet_corners(mask: np.ndarray, min_area: float = 40.0, refine: bool = True) -> list[np.ndarray]:
    """Inner-corner quads (image order TL, TR, BR, BL) from the holes of frame blobs.

    A hole must approximate to a convex quadrilateral covering >= 75% of its contour area, with no side more than
    4x another, and at least ``min_area`` px^2. ``refine`` fits lines to the sides for sub-pixel corners.
    """
    cnts, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    quads: list[np.ndarray] = []
    if hier is None:
        return quads
    for i, c in enumerate(cnts):
        if hier[0][i][3] < 0:                                 # an outer contour, not a hole
            continue
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        peri = cv2.arcLength(c, True)
        ap = None
        for eps in (0.02, 0.04, 0.06, 0.08, 0.1):
            cand = cv2.approxPolyDP(c, eps * peri, True)
            if len(cand) == 4:
                ap = cand
                break
        if ap is None:
            continue
        q = ap.reshape(4, 2).astype(np.float64)
        if cv2.contourArea(ap) < 0.75 * area or not cv2.isContourConvex(ap):
            continue
        e = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)
        if e.max() > 4.0 * max(e.min(), 1e-6):
            continue
        r = _refine_quad(c, q) if refine else None
        quads.append(canon(r if r is not None else q))
    return quads


class GateNetLiveDetector:
    """Frame mask -> opening corners, one ``(n, 4, 2)`` tensor per frame in Isaac gate-local order."""

    # canonical TL, TR, BR, BL -> Isaac gate-local order (TR, TL, BL, BR); ``[1, 0, 3, 2]`` is its own inverse
    _TO_ISAAC = [1, 0, 3, 2]

    def __init__(self, onnx_path: str, device, thresh: float = 0.5, min_area: float = 40.0, fp16: bool = True):
        import onnx
        from onnx2torch import convert

        self.model = convert(onnx.load(onnx_path)).eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device, self.thresh, self.min_area = device, thresh, min_area
        self.fp16 = fp16 and str(device).startswith("cuda")
        print(f"[gatenet] {onnx_path} on {device} ({'fp16' if self.fp16 else 'fp32'}), mask > {thresh}, min hole {min_area} px^2", flush=True)

    @torch.no_grad()
    def masks(self, frames_bhwc: torch.Tensor) -> torch.Tensor:
        x = frames_bhwc[..., :3].permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=GATENET_INPUT_HW, mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            y = self.model(x)
        return y.float()[:, 0]                                # sigmoid is the graph's last op

    @torch.no_grad()
    def detect_all(self, frames_bhwc: torch.Tensor) -> list[torch.Tensor]:
        assert frames_bhwc.ndim == 4, frames_bhwc.shape
        empty = torch.zeros((0, 4, 2), dtype=torch.float32, device=frames_bhwc.device)
        if frames_bhwc.shape[0] == 0:
            return []
        b, h, w = frames_bhwc.shape[:3]
        m = (self.masks(frames_bhwc) > self.thresh).to(torch.uint8).cpu().numpy()
        scale = np.array([w / GATENET_INPUT_HW[1], h / GATENET_INPUT_HW[0]])
        out = []
        for i in range(b):
            quads = gatenet_corners(m[i], self.min_area)
            if not quads:
                out.append(empty)
                continue
            arr = (np.stack(quads) * scale)[:, self._TO_ISAAC]
            out.append(torch.as_tensor(arr, dtype=torch.float32, device=frames_bhwc.device))
        return out
