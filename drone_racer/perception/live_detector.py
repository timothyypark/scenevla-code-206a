# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""The real gate detector, batched over Isaac environments, on the GPU.

Everything else in this repo feeds the policy gate corners projected
analytically from the simulator's true gate poses, with a measured but still
synthetic noise model on top (:func:`drone_racer.mdp.observations.gate_corners_image`).
This module is the other half: it runs the *actual* deployed detector —
``yolo26n-pose-gate.pt``, the AI Grand Prix gate keypoint model — on rendered
FPV frames and returns corners in exactly the format the policy already
consumes, so the same 33-D observation can be produced by real perception
instead of a model of it.

Contract, verified against the deployed stack
(``aigp-q2-grantdev/q2ppo/isaac_aigp_interface.py::detector_corners_to_isaac``)
and against the model's raw output on a labelled AI-GP frame:

* The model emits four keypoints per gate in image order **TL, TR, BR, BL**.
* Isaac's gate command stores the inner square as local
  ``[-y,+z], [+y,+z], [+y,-z], [-y,-z]``, which on the Q2 approach side projects
  as image **TR, TL, BL, BR** — the detector order reindexed by ``[1, 0, 3, 2]``.
* Corners are normalised ``u/640, v/360`` and clamped to ``[0, 1]``, matching
  ``pinhole_project_norm``; the visibility flag is 1.0 for a corner that came
  from a confident detection and 0.0 otherwise.

so the tensor this returns is drop-in for the ``(u, v, vis)`` triples that
``gate_corners_image`` produces analytically.

The one environment wrinkle: ``ultralytics`` requires ``filelock>=3.16.1`` for
an ``AsyncFileLock`` it uses only in dataset *conversion*, while ``isaacsim-core``
pins ``filelock==3.13.1``. Inference never touches that path, so we shim the
name onto the pinned filelock rather than disturbing Isaac's dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# --- filelock shim (see module docstring) --- must precede the ultralytics import.
import filelock as _filelock

if not hasattr(_filelock, "AsyncFileLock"):

    class _AsyncFileLock(_filelock.FileLock):
        async def __aenter__(self):  # pragma: no cover - never hit in inference
            self.acquire()
            return self

        async def __aexit__(self, *exc):  # pragma: no cover
            self.release()

    _filelock.AsyncFileLock = _AsyncFileLock

# Detector output keypoint order (TL, TR, BR, BL) -> Isaac gate-local corner order.
# Bit-identical to isaac_aigp_interface.detector_corners_to_isaac.
_ISAAC_CORNER_ORDER = (1, 0, 3, 2)


@dataclass
class LiveDetectorConfig:
    """Detector knobs. Defaults track the deployed ``UltralyticsYoloPoseConfig``."""

    model_path: str
    imgsz: int = 640
    conf: float = 0.25
    keypoint_conf: float = 0.15
    width: int = 640
    height: int = 360
    half: bool = True  # fp16 inference; ~2x throughput, no accuracy cost on this model


class LiveGateDetector:
    """Batched YOLO26 gate-keypoint detector returning Isaac-format corners.

    One instance holds one GPU model and is called once per detector tick with a
    stack of rendered frames — one per environment that carries a camera.
    """

    def __init__(self, cfg: LiveDetectorConfig, device: str | torch.device = "cuda:0"):
        from ultralytics import YOLO  # local import: keeps Isaac boot free of ultralytics

        self.cfg = cfg
        self.device = torch.device(device)
        self._model = YOLO(cfg.model_path)
        # fp16 via the current ultralytics kwarg ('half' is deprecated for 'quantize');
        # matches the deployed UltralyticsYoloPoseGateDetector.
        self._predict_kwargs = dict(
            device=self.device.index or 0, imgsz=cfg.imgsz, conf=cfg.conf, verbose=False
        )
        if cfg.half:
            self._predict_kwargs["quantize"] = 16
        # Warm the CUDA graphs / autotuner once so the first real tick is not an outlier.
        warm = np.zeros((cfg.height, cfg.width, 3), dtype=np.uint8)
        self._model.predict(warm, **self._predict_kwargs)

    @torch.no_grad()
    def detect(
        self,
        frames_bhwc: torch.Tensor,
        expected_uv: torch.Tensor | None = None,
        assoc_tol: float = 0.15,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Detect the target gate in each frame.

        Args:
            frames_bhwc: ``(B, H, W, C)`` uint8 RGB (or RGBA) rendered frames, on
                any device. ``C`` may be 3 or 4; the alpha channel is dropped.
            expected_uv: optional ``(B, 2)`` normalised image centre where the
                *target* gate is expected (from the known map). When given, the
                detection nearest that point is chosen and accepted only if it
                lies within ``assoc_tol`` (normalised units) — the map-based gate
                ASSOCIATION the deployed stack performs. Without it, the
                highest-confidence detection is taken, which on a multi-gate
                course silently hands the policy the wrong gate's corners.
            assoc_tol: association gate on centre distance (0.15 ~ 100 px).

        Returns:
            ``corners``: ``(B, 4, 3)`` float32 ``[u, v, vis]`` per corner, u/v in
            ``[0, 1]``, in Isaac gate-local order, on ``frames_bhwc.device``.
            ``detected``: ``(B,)`` bool, True where an accepted detection exists.

        A frame with no accepted detection returns all-zero corners with
        ``vis = 0`` — the caller decides whether to hold the last corners, fall
        back to the map projection, or treat it as a dropout.
        """
        assert frames_bhwc.ndim == 4, frames_bhwc.shape
        b = frames_bhwc.shape[0]
        out_device = frames_bhwc.device
        # ultralytics' BCHW-tensor path requires stride-32 dims (360 is not); its
        # list-of-arrays path letterboxes any size internally. numpy inputs are
        # assumed BGR (cv2 convention), so flip Isaac's RGB before handing it over.
        bgr = frames_bhwc[..., :3].flip(-1)
        if bgr.dtype != torch.uint8:
            bgr = bgr.to(torch.uint8)
        arrays = [np.ascontiguousarray(f) for f in bgr.cpu().numpy()]
        results = self._model.predict(arrays, **self._predict_kwargs)

        corners = torch.zeros((b, 4, 3), dtype=torch.float32, device=out_device)
        detected = torch.zeros((b,), dtype=torch.bool, device=out_device)
        scale = torch.tensor(
            [1.0 / self.cfg.width, 1.0 / self.cfg.height], device=out_device
        )
        for i, res in enumerate(results):
            if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
                continue
            kxy_all = res.keypoints.xy  # (n_det, 4, 2) px, order TL,TR,BR,BL
            if kxy_all.ndim != 3 or kxy_all.shape[1] != 4:
                continue
            n_det = kxy_all.shape[0]
            kconf_all = (
                res.keypoints.conf
                if res.keypoints.conf is not None
                else torch.ones(n_det, 4, device=kxy_all.device)
            )
            # Candidates: all four corners confidently localised.
            ok = (kconf_all >= self.cfg.keypoint_conf).all(dim=1).to(out_device)
            if not bool(ok.any()):
                continue
            if expected_uv is not None:
                # ASSOCIATION: the detection nearest the map-projected target,
                # accepted only within assoc_tol. Other gates in view (or false
                # positives) are ignored rather than fed to the policy as the target.
                centers = (kxy_all.to(out_device).float() * scale).mean(dim=1)  # (n_det, 2)
                dist = (centers - expected_uv[i].to(out_device).float()).norm(dim=1)
                dist = torch.where(ok, dist, torch.full_like(dist, 1e9))
                j = int(torch.argmin(dist))
                if float(dist[j]) > assoc_tol:
                    continue  # nothing near the target -> treat as a dropout
            else:
                conf = res.boxes.conf.to(out_device).float()
                conf = torch.where(ok, conf, torch.full_like(conf, -1.0))
                j = int(torch.argmax(conf))
            uv = (kxy_all[j].to(out_device).float() * scale).clamp_(0.0, 1.0)
            uv = uv[list(_ISAAC_CORNER_ORDER)]  # -> Isaac gate-local order
            corners[i, :, :2] = uv
            corners[i, :, 2] = 1.0
            detected[i] = True
        return corners, detected

    @torch.no_grad()
    def detect_all(self, frames_bhwc: torch.Tensor) -> list[torch.Tensor]:
        """Every confident gate detection in each frame, for external association.

        Returns one ``(n_det, 4, 2)`` float32 tensor per frame — corner PIXEL
        coordinates (not normalised, not clamped) already reindexed into Isaac
        gate-local order — containing only detections whose four keypoints all
        clear ``keypoint_conf``. Which of them (if any) is the target gate is
        the caller's decision: the deployed stack decides it by global
        assignment against the map projection of every unpassed gate
        (``perception/map_localizer.py::associate``), and
        :func:`drone_racer.mdp.observations_live.gate_corners_live` reproduces
        that rule on these lists.
        """
        assert frames_bhwc.ndim == 4, frames_bhwc.shape
        out_device = frames_bhwc.device
        order = list(_ISAAC_CORNER_ORDER)
        empty = torch.zeros((0, 4, 2), dtype=torch.float32, device=out_device)
        if frames_bhwc.shape[0] == 0:
            return []
        bgr = frames_bhwc[..., :3].flip(-1)
        if bgr.dtype != torch.uint8:
            bgr = bgr.to(torch.uint8)
        arrays = [np.ascontiguousarray(f) for f in bgr.cpu().numpy()]
        results = self._model.predict(arrays, **self._predict_kwargs)
        out: list[torch.Tensor] = []
        for res in results:
            if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
                out.append(empty)
                continue
            kxy = res.keypoints.xy
            if kxy.ndim != 3 or kxy.shape[1] != 4:
                out.append(empty)
                continue
            kconf = res.keypoints.conf
            if kconf is None:
                kconf = torch.ones(kxy.shape[0], 4, device=kxy.device)
            ok = (kconf >= self.cfg.keypoint_conf).all(dim=1)
            kxy = kxy[ok][:, order].float().to(out_device)
            out.append(kxy if kxy.shape[0] > 0 else empty)
        return out
