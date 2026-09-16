# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Score GatePoseNet-MG against simulator ground truth while a policy flies.

Hooked into ``scripts/eval_pad_start.py --gpn_probe``: at every 30 Hz camera
tick the net sees the rendered FPV frame and the (optionally VIO-noised)
camera-optical ego motion, and its TARGET query is scored against the true
target gate: outer-corner pixel error (in our Isaac corner order, plus an
order-free variant that detects ordering mistakes), fly-through-centre pixel
error, metric position error (camera optical), and whether it picked the right
gate -- split by how much of the gate is in frame (visible / partial / blind)
and by distance. The deployed detector+association+map channel the policy is
flying on (``gate_uv``, inner corners) is scored on the same frames for
comparison.
"""

from __future__ import annotations

import json
import math

import numpy as np
import torch

from drone_racer.assets.cameras import AIGP_CAMERA
from drone_racer.mdp.observations import gate_corners_image, points_to_body_frame
from drone_racer.utils.gate_keypoint_projector import body_camera_rotation

from .gpn import GatePoseNetRunner, camera_optical_ego, canonical_tltrbrbl

ISAAC_FROM_TLTRBRBL = [1, 0, 3, 2]
W, H = 640.0, 360.0


class GpnProbe:
    def __init__(self, env, command, vel_noise_mps: float = 0.0, tick_hz: float = 30.0):
        self.env = env
        self.cmd = command
        self.n = env.num_envs
        self.dev = env.device
        self.runner = GatePoseNetRunner(self.n, self.dev)
        self.cam = {k: getattr(AIGP_CAMERA, k) for k in ("fx", "fy", "cx", "cy", "width", "height", "tilt_deg")}
        self.r_bc = body_camera_rotation(self.cam["tilt_deg"]).to(self.dev)
        self.tick_hz = tick_hz
        self.last_frame = torch.full((self.n,), -1, dtype=torch.long, device=self.dev)
        self.vel_noise = vel_noise_mps
        self.verr = torch.zeros(self.n, 3, device=self.dev)
        self.rec = {k: [] for k in ("state", "dist", "corner_px", "corner_px_orderfree", "center_px",
                                    "pos_m", "id_ok", "pipe_px")}

    def _gt(self):
        env, n = self.env, self.n
        kw = dict(bearing_mrad=(0.0, 0.0), range_frac=(0.0, 0.0), far_range_m=20.0, **self.cam)
        outer = gate_corners_image(env, "target", "target_gate_outer_corners_w", coordinate_limit=3.0, **kw).reshape(n, 4, 3)
        inner = gate_corners_image(env, "target", "target_gate_inner_corners_w", **kw).reshape(n, 4, 3)
        centre_w = self.cmd.next_gate_w[:, :3].unsqueeze(1)
        p_b = points_to_body_frame(env, centre_w).reshape(n, 3)
        p_gl = p_b @ self.r_bc
        p_opt = p_gl * torch.tensor([1.0, -1.0, -1.0], device=self.dev)
        depth = -p_gl[:, 2]
        cu = (self.cam["fx"] * p_gl[:, 0] / depth.clamp(min=0.01) + self.cam["cx"]) / W
        cv = (self.cam["cy"] - self.cam["fy"] * p_gl[:, 1] / depth.clamp(min=0.01)) / H
        return outer, inner, p_opt, torch.stack([cu, cv], -1), depth

    @torch.no_grad()
    def update(self, live: torch.Tensor, obs_policy: torch.Tensor):
        env = self.env
        step = env.episode_length_buf
        now = step.float() * env.step_dt
        frame = torch.floor(now * self.tick_hz).long()
        reset = step == 0
        tick = ((frame != self.last_frame) | reset) & live
        self.last_frame = torch.where(tick, frame, self.last_frame)
        # VIO-like velocity error for the ego input (AR(1), tau 1.5 s), zero on reset
        vel_b = None
        if self.vel_noise > 0:
            a = math.exp(-env.step_dt / 1.5)
            self.verr = a * self.verr + math.sqrt(1 - a * a) * self.vel_noise * torch.randn_like(self.verr)
            self.verr[reset] = 0.0
            vel_b = env.scene["robot"].data.root_lin_vel_b + self.verr
        ego = camera_optical_ego(env, self.r_bc, 1.0 / self.tick_hz, vel_b)
        idx = torch.nonzero(tick, as_tuple=False).flatten()
        out = self.runner.step(env.scene["fpv"].data.output["rgb"], ego, idx, reset)
        if idx.numel() == 0 or out is None:
            return
        outer, inner, p_opt, c_uv, depth = self._gt()
        q = out["target_logit"][idx].argmax(-1)
        rows = torch.arange(idx.numel(), device=self.dev)
        g_corners = canonical_tltrbrbl(out["corners_uv"][idx][rows, q])[:, ISAAC_FROM_TLTRBRBL]  # (t,4,2)
        g_centre = out["center_uv"][idx][rows, q]
        g_pos = out["position"][idx][rows, q]
        gt = outer[idx]
        px = torch.tensor([W, H], device=self.dev)
        err = ((g_corners - gt[..., :2]) * px).norm(dim=-1)                          # (t,4)
        err_c = err.mean(-1)
        shifts = torch.stack([(((torch.roll(g_corners, s, 1)) - gt[..., :2]) * px).norm(dim=-1).mean(-1) for s in range(4)], -1)
        err_free = shifts.min(-1).values
        n_in = (gt[..., 2] > 0.5).sum(-1)
        state = torch.where(n_in >= 2, 0, torch.where(n_in == 1, 1, 2))              # 0 visible, 1 partial, 2 blind
        front = depth[idx] > 0.3
        centre_px = ((g_centre - c_uv[idx]) * px).norm(dim=-1)
        pos_m = (g_pos - p_opt[idx]).norm(dim=-1)
        id_ok = (centre_px < 64.0) | ~front
        # the deployed channel the policy flies on (inner corners, clamped) vs truth, when truth is visible
        pipe = obs_policy[idx, 9:21].reshape(-1, 4, 3)
        gi = inner[idx]
        both = (pipe[..., 2] > 0.5) & (gi[..., 2] > 0.5)
        pe = ((pipe[..., :2] - gi[..., :2]) * px).norm(dim=-1)
        pipe_px = torch.where(both.any(-1), (pe * both).sum(-1) / both.sum(-1).clamp(min=1), torch.full_like(err_c, float("nan")))
        dist = p_opt[idx].norm(dim=-1)
        for k, v in (("state", state), ("dist", dist), ("corner_px", err_c), ("corner_px_orderfree", err_free),
                     ("center_px", centre_px), ("pos_m", pos_m), ("id_ok", id_ok.float()), ("pipe_px", pipe_px)):
            self.rec[k].append(v.detach().cpu().numpy())

    def summary(self) -> dict:
        r = {k: np.concatenate(v) if v else np.zeros(0) for k, v in self.rec.items()}
        out = {"samples": int(r["state"].size)}
        def stats(mask, key):
            x = r[key][mask]; x = x[np.isfinite(x)]
            return None if x.size == 0 else {"median": round(float(np.median(x)), 3), "p90": round(float(np.percentile(x, 90)), 3), "n": int(x.size)}
        for sname, sval in (("visible", 0), ("partial", 1), ("blind", 2)):
            m = r["state"] == sval
            out[sname] = {"frac": round(float(m.mean()) if m.size else 0, 3),
                          "gpn_outer_corner_px": stats(m, "corner_px"),
                          "gpn_outer_corner_px_orderfree": stats(m, "corner_px_orderfree"),
                          "gpn_center_px": stats(m, "center_px"),
                          "gpn_position_m": stats(m, "pos_m"),
                          "gpn_target_id_ok": round(float(r["id_ok"][m].mean()), 3) if m.any() else None,
                          "deployed_pipeline_inner_px": stats(m, "pipe_px")}
        for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 1e9)):
            m = (r["state"] == 0) & (r["dist"] >= lo) & (r["dist"] < hi)
            out[f"visible_{lo}-{int(hi) if hi < 1e8 else 'inf'}m"] = {"gpn_outer_corner_px": stats(m, "corner_px"), "gpn_position_m": stats(m, "pos_m"),
                                                                    "deployed_pipeline_inner_px": stats(m, "pipe_px")}
        return out

    def dump(self, path: str):
        s = self.summary()
        with open(path, "w") as f:
            json.dump(s, f, indent=2)
        print("GPN_PROBE_JSON " + json.dumps(s), flush=True)
