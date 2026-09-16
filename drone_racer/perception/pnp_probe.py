# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Accuracy of the deployed gate detector + PnP on rendered frames, against simulator truth.

Hooked into ``scripts/eval_pilot.py --pnp_probe OUT.json`` on a camera task, so the learning-free pilot flies whole
laps while it runs. At every ``tick_hz`` tick of each flying environment it:

* runs the real YOLO pose detector (:class:`LiveGateDetector.detect_all`) on the rendered FPV frame;
* matches each detection to the nearest true gate among the target and the next seven (mean distance between the
  canonically ordered inner corners), accepting it within ``match_frac`` of that gate's apparent size;
* solves the deployed PnP (``aigp-q2-grantdev/perception/map_localizer.py``: OpenCV ``SOLVEPNP_IPPE_SQUARE`` on the
  1.5 m inner square, detector corner order TL, TR, BR, BL, zero distortion) for the gate centre in the camera frame.

Errors of that centre against the true gate centre are binned by true range, for every matched gate and for the
target gate alone. The same corners are also solved with ``SOLVEPNP_SQPNP``: on perfect synthetic corners OpenCV 4.11's
``IPPE_SQUARE`` (the deployed call, float64 (4, 2) points) returns the wrong one of its two solutions on most poses
(centre off by 7 cm median, 46 cm worst) while SQPNP is exact, so the two columns separate solver error from detector
error. Detection rate counts gates whose four inner corners are in frame and ahead of the camera.
Association is by truth here, so the numbers are detector + PnP accuracy, not association failures.
Every matched detection is also saved raw (``<out>_raw.npz``: environment, time, gate index, true gate centre and the
error vector of both solvers in the camera optical frame, detected and true inner corners in pixels), so the pilot can
replay the measured errors and corner filters can be evaluated offline.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from drone_racer.assets.cameras import AIGP_CAMERA
from drone_racer.perception.gpn import canonical_tltrbrbl
from drone_racer.perception.gpn_dataset import GpnDatasetDumper
from drone_racer.perception.live_detector import LiveDetectorConfig, LiveGateDetector

BINS = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, 12.0), (12.0, 60.0)]
_DETECTOR_ORDER = [1, 0, 3, 2]  # detect_all returns Isaac gate-local order; the reindex is its own inverse


class PnpProbe:
    def __init__(self, env, command, out_path: str, model_path: str, tick_hz: float = 10.0, match_frac: float = 0.25):
        import cv2

        self.cv2 = cv2
        self.env, self.cmd, self.out = env, command, out_path
        # truth labels exactly as the GatePoseNet dataset computes them (camera optical frame, canonical corners)
        self.labeller = GpnDatasetDumper(env, command, out_path + ".labels", {"purpose": "pnp probe truth"}, max_samples=0)
        cam = AIGP_CAMERA
        self.W, self.H = float(cam.width), float(cam.height)
        self.K = np.array([[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        h = 0.75
        self.obj = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float64)
        self.detector = LiveGateDetector(LiveDetectorConfig(model_path=model_path), device=env.device)
        self.tick_hz, self.match_frac = tick_hz, match_frac
        self.last_frame = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self.matched = []   # [range, is_target, err3d, err_lateral, err_depth, corner_px, reproj_px, sq_err3d, sq_lat, sq_depth]
        self.visible = []   # [range, is_target, detected]
        self.frames = 0
        self.false_positives = 0
        self.pnp_failures = 0
        self.raw = {k: [] for k in ("env", "t", "gate", "pos", "err_ippe", "err_sqpnp", "corners_det", "corners_true", "reproj")}

    @torch.no_grad()
    def update(self, live: torch.Tensor):
        env = self.env
        step = env.episode_length_buf
        frame = torch.floor(step.float() * env.step_dt * self.tick_hz).long()
        tick = ((frame != self.last_frame) | (step == 0)) & live
        self.last_frame = torch.where(tick, frame, self.last_frame)
        idx = torch.nonzero(tick, as_tuple=False).flatten()
        if idx.numel() == 0:
            return
        dets = self.detector.detect_all(env.scene["fpv"].data.output["rgb"][idx, ..., :3])
        lab = self.labeller._labels(idx)
        pos = lab["pos"].cpu().numpy()                                               # (t, 8, 3)
        inner = lab["inner"].cpu().numpy() * np.array([self.W, self.H])             # (t, 8, 4, 2) px, canonical
        front = lab["front"].cpu().numpy()
        gidx = lab["gate_idx"].cpu().numpy()
        t_now = (env.episode_length_buf[idx].float() * env.step_dt).cpu().numpy()
        env_ids = idx.cpu().numpy()
        for j in range(idx.numel()):
            self.frames += 1
            rng = np.linalg.norm(pos[j], axis=-1)
            in_img = np.all((inner[j, ..., 0] >= 0) & (inner[j, ..., 0] < self.W)
                            & (inner[j, ..., 1] >= 0) & (inner[j, ..., 1] < self.H), axis=-1)
            vis = front[j] & in_img
            size = np.linalg.norm(np.roll(inner[j], -1, axis=1) - inner[j], axis=-1).mean(-1)   # (8,) apparent side px
            detected = np.zeros(8, dtype=bool)
            d = dets[j].cpu().numpy() if j < len(dets) else np.zeros((0, 4, 2), np.float32)
            for c in d:
                c_det = c[_DETECTOR_ORDER].astype(np.float64)                        # TL, TR, BR, BL as the model emits
                c_can = canonical_tltrbrbl(torch.as_tensor(c_det, dtype=torch.float32).view(1, 1, 4, 2)).view(4, 2).numpy()
                dist = np.where(front[j], np.linalg.norm(inner[j] - c_can[None], axis=-1).mean(-1), np.inf)
                k = int(np.argmin(dist))
                if not np.isfinite(dist[k]) or dist[k] > max(6.0, self.match_frac * size[k]):
                    self.false_positives += 1
                    continue
                ok, rvec, tvec = self.cv2.solvePnP(self.obj, c_det, self.K, None, flags=self.cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    self.pnp_failures += 1
                    continue
                proj, _ = self.cv2.projectPoints(self.obj, rvec, tvec, self.K, None)
                reproj = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - c_det) ** 2, axis=1))))
                err = np.asarray(tvec, dtype=float).reshape(3) - pos[j, k]
                ok_sq, _, tvec_sq = self.cv2.solvePnP(self.obj, c_det, self.K, None, flags=self.cv2.SOLVEPNP_SQPNP)
                err_sq = (np.asarray(tvec_sq, dtype=float).reshape(3) - pos[j, k]) if ok_sq else np.full(3, np.nan)
                detected[k] = True
                for key, val in (("env", env_ids[j]), ("t", t_now[j]), ("gate", gidx[j, k]), ("pos", pos[j, k]), ("err_ippe", err),
                                 ("err_sqpnp", err_sq), ("corners_det", c_can), ("corners_true", inner[j, k]), ("reproj", reproj)):
                    self.raw[key].append(val)
                self.matched.append([rng[k], float(k == 0), float(np.linalg.norm(err)), float(np.hypot(err[0], err[1])),
                                     float(err[2]), float(dist[k]), reproj, float(np.linalg.norm(err_sq)),
                                     float(np.hypot(err_sq[0], err_sq[1])), float(err_sq[2])])
            for k in np.nonzero(vis)[0]:
                self.visible.append([rng[k], float(k == 0), float(detected[k])])

    def close(self) -> dict:
        m = np.asarray(self.matched, dtype=float).reshape(-1, 10)
        v = np.asarray(self.visible, dtype=float).reshape(-1, 3)

        def stats(sel_m, sel_v):
            out = {"visible": int(sel_v.sum()), "detection_rate": float(v[sel_v, 2].mean()) if sel_v.any() else None,
                   "matched": int(sel_m.sum())}
            if sel_m.any():
                e = m[sel_m]
                out.update({"pos_err_median_m": float(np.median(e[:, 2])), "pos_err_p90_m": float(np.percentile(e[:, 2], 90)),
                            "lateral_err_median_m": float(np.median(e[:, 3])), "depth_err_median_abs_m": float(np.median(np.abs(e[:, 4]))),
                            "depth_bias_median_m": float(np.median(e[:, 4])), "corner_err_median_px": float(np.median(e[:, 5])),
                            "reproj_median_px": float(np.median(e[:, 6])),
                            "share_within_0p3m": float((e[:, 2] <= 0.3).mean()),
                            "sqpnp_pos_err_median_m": float(np.nanmedian(e[:, 7])), "sqpnp_pos_err_p90_m": float(np.nanpercentile(e[:, 7], 90)),
                            "sqpnp_lateral_err_median_m": float(np.nanmedian(e[:, 8])),
                            "sqpnp_depth_err_median_abs_m": float(np.nanmedian(np.abs(e[:, 9]))),
                            "sqpnp_share_within_0p3m": float(np.nanmean(e[:, 7] <= 0.3))})
            return out

        res = {"frames": self.frames, "false_positives": self.false_positives, "pnp_failures": self.pnp_failures,
               "camera": {"fx": float(self.K[0, 0]), "width": self.W, "height": self.H}, "bins": {}, "target_bins": {}}
        for lo, hi in BINS:
            key = f"{lo:g}-{hi:g}m"
            in_m = (m[:, 0] >= lo) & (m[:, 0] < hi) if len(m) else np.zeros(0, bool)
            in_v = (v[:, 0] >= lo) & (v[:, 0] < hi) if len(v) else np.zeros(0, bool)
            res["bins"][key] = stats(in_m, in_v)
            res["target_bins"][key] = stats(in_m & (m[:, 1] > 0.5) if len(m) else in_m, in_v & (v[:, 1] > 0.5) if len(v) else in_v)
        res["all"] = stats(np.ones(len(m), bool), np.ones(len(v), bool))
        raw_path = os.path.splitext(self.out)[0] + "_raw.npz"
        np.savez_compressed(raw_path, **{k: np.asarray(val, dtype=np.float32) for k, val in self.raw.items()})
        res["raw"] = raw_path
        os.makedirs(os.path.dirname(os.path.abspath(self.out)), exist_ok=True)
        with open(self.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"[pnp_probe] frames {self.frames}, matched detections {len(m)}, false positives {self.false_positives}, "
              f"PnP failures {self.pnp_failures} -> {self.out}", flush=True)
        for key, s in res["bins"].items():
            if s["visible"] or s["matched"]:
                print(f"[pnp_probe] {key:>7}: visible {s['visible']:6d} det {s['detection_rate'] if s['detection_rate'] is None else round(s['detection_rate'], 3)}"
                      f"  matched {s['matched']:6d}  pos err med {s.get('pos_err_median_m', float('nan')):.3f} m"
                      f" p90 {s.get('pos_err_p90_m', float('nan')):.3f} m  lateral {s.get('lateral_err_median_m', float('nan')):.3f} m"
                      f"  depth {s.get('depth_err_median_abs_m', float('nan')):.3f} m  <=0.3 m {s.get('share_within_0p3m', float('nan')):.2f}"
                      f"  corners {s.get('corner_err_median_px', float('nan')):.1f} px"
                      f"  | SQPNP med {s.get('sqpnp_pos_err_median_m', float('nan')):.3f} m p90 {s.get('sqpnp_pos_err_p90_m', float('nan')):.3f} m"
                      f" <=0.3 m {s.get('sqpnp_share_within_0p3m', float('nan')):.2f}", flush=True)
        return res
