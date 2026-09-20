# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Policy-conditioned training data for GatePoseNet-MG, recorded while a policy races.

Hooked into the removed ``scripts/eval_pad_start.py --dump_gpn_dataset DIR`` (``git show 45b1779:scripts/eval_pad_start.py``). At every 30 Hz
camera tick of every still-flying environment it stores the net's native input
and full labels for the target gate and the next seven along the course:

* ``rgb``     (N, 192, 320, 3) uint8 -- the FPV frame at GatePoseNet's input size
* ``ego``     (N, 7) camera-optical [v m/s (3), w rad/s (3), dt s], TRUE motion
* ``pos``     (N, 8, 3) gate-centre position, camera optical (+X right, +Y down, +Z fwd), m
* ``R``       (N, 8, 3, 3) R_opt_gate with OUR gate frame (+x = fly-through axis,
              +y left, +z up); GatePoseNet's frame has the fly-through axis on z
* ``outer`` / ``inner`` (N, 8, 4, 2) image-normalised corners, canonical image
              TL/TR/BR/BL (angle sort about the centroid), defined off-screen too
* ``center``  (N, 8, 2) fly-through centre (u, v); ``n_in`` (N, 8) outer corners in
              frame; ``front`` (N, 8) centre ahead of the camera; ``gate_idx`` (N, 8);
              ``is_target`` (N, 8)
* ``env``, ``t`` (episode time, s), ``step`` -- consecutive ticks of one env form a
              sequence, so ConvGRU windows (T = 8) can be cut directly.

Shards are written as compressed ``.npz`` every ``shard_size`` samples, with a
``manifest.json`` (camera, conventions, source policy / task / plant).
"""

from __future__ import annotations

import json
import os

import isaaclab.utils.math as math_utils
import numpy as np
import torch
import torch.nn.functional as F

from hardware.cameras import AIGP_CAMERA
from drone_racer.utils.gate_keypoint_projector import body_camera_rotation

from .gpn import canonical_tltrbrbl

K = 8
FLIP = torch.tensor([1.0, -1.0, -1.0])


class GpnDatasetDumper:
    def __init__(self, env, command, out_dir: str, meta: dict, max_samples: int = 30000,
                 shard_size: int = 2000, tick_hz: float = 30.0):
        self.env, self.cmd, self.dev = env, command, env.device
        self.n = env.num_envs
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.cam = AIGP_CAMERA
        self.r_bc = body_camera_rotation(self.cam.tilt_deg).to(self.dev)
        self.tick_hz, self.max, self.shard_size = tick_hz, max_samples, shard_size
        self.last_frame = torch.full((self.n,), -1, dtype=torch.long, device=self.dev)
        self.buf, self.count, self.shard = {}, 0, 0
        man = {"camera": {k: getattr(self.cam, k) for k in ("fx", "fy", "cx", "cy", "width", "height", "tilt_deg")},
               "rgb_size": [192, 320], "tick_hz": tick_hz, "gates_per_sample": K,
               "frames": {"camera_optical": "+X right, +Y down, +Z forward",
                          "gate": "OUR gate frame: +x fly-through, +y left, +z up (GatePoseNet uses fly-through on z)",
                          "corners": "image-normalised (u=x/W, v=y/H), canonical image TL,TR,BR,BL by angle about the centroid"},
               "ego": "TRUE camera-optical [v, w, dt]; add VIO noise at training time", **meta}
        with open(os.path.join(out_dir, "manifest.json"), "w") as f:
            json.dump(man, f, indent=2)

    def _labels(self, idx):
        env, cmd, dev = self.env, self.cmd, self.dev
        robot = env.scene["robot"]
        rp, rq = robot.data.root_pos_w[idx], robot.data.root_quat_w[idx]
        t = idx.numel()
        g0 = cmd.next_gate_idx[idx].long()
        G = cmd.num_gates
        gidx = (g0.unsqueeze(1) + torch.arange(K, device=dev)).clamp(max=G - 1)       # (t,K)
        link = cmd.track.data.object_link_pos_w[idx.unsqueeze(1), gidx]              # (t,K,3)
        gq = cmd.track.data.object_quat_w[idx.unsqueeze(1), gidx]                    # (t,K,4)
        centre = cmd._gate_center_w(link)
        kp = cmd._compute_keypoints_w(centre.reshape(-1, 3), gq.reshape(-1, 4)).reshape(t, K, 8, 3)
        pts = torch.cat([centre.unsqueeze(2), kp], dim=2)                            # (t,K,9,3)
        inv = math_utils.quat_inv(rq)
        rel = pts - rp.view(t, 1, 1, 3)
        p_b = math_utils.quat_apply(inv.view(t, 1, 1, 4).expand(t, K, 9, 4).reshape(-1, 4), rel.reshape(-1, 3)).reshape(t, K, 9, 3)
        p_gl = p_b @ self.r_bc
        depth = -p_gl[..., 2]
        d = depth.clamp(min=0.01)
        u = (self.cam.fx * p_gl[..., 0] / d + self.cam.cx) / self.cam.width
        v = (self.cam.cy - self.cam.fy * p_gl[..., 1] / d) / self.cam.height
        uv = torch.stack([u, v], -1)
        inside = (depth > 0.01) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        pos = p_gl[:, :, 0] * FLIP.to(dev)
        # R_opt_gate = F * R_bc^T * R_w_body^T * R_w_gate
        Rwb = math_utils.matrix_from_quat(rq)
        Rwg = math_utils.matrix_from_quat(gq.reshape(-1, 4)).reshape(t, K, 3, 3)
        Rcb = (torch.diag(FLIP.to(dev)) @ self.r_bc.T).view(1, 3, 3) @ Rwb.transpose(1, 2)
        R = Rcb.unsqueeze(1) @ Rwg
        inner = canonical_tltrbrbl(uv[:, :, 1:5])
        outer, n_in = canonical_tltrbrbl(uv[:, :, 5:9], inside[:, :, 5:9].float())
        return {"pos": pos, "R": R, "outer": outer, "inner": inner, "center": uv[:, :, 0],
                "n_in": n_in.sum(-1).to(torch.int8), "front": depth[:, :, 0] > 0.3, "gate_idx": gidx.to(torch.int16),
                "is_target": (torch.arange(K, device=dev) == 0).expand(t, K)}

    @torch.no_grad()
    def update(self, live: torch.Tensor):
        if self.count >= self.max:
            return
        env = self.env
        step = env.episode_length_buf
        now = step.float() * env.step_dt
        frame = torch.floor(now * self.tick_hz).long()
        tick = ((frame != self.last_frame) | (step == 0)) & live
        self.last_frame = torch.where(tick, frame, self.last_frame)
        idx = torch.nonzero(tick, as_tuple=False).flatten()
        if idx.numel() == 0:
            return
        rgb = env.scene["fpv"].data.output["rgb"][idx, ..., :3].permute(0, 3, 1, 2).float()
        rgb = F.interpolate(rgb, size=(192, 320), mode="area").round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
        robot = env.scene["robot"]
        flip = FLIP.to(self.dev)
        vel = (robot.data.root_lin_vel_b[idx] @ self.r_bc) * flip
        ang = (robot.data.root_ang_vel_b[idx] @ self.r_bc) * flip
        ego = torch.cat([vel, ang, torch.full((idx.numel(), 1), 1.0 / self.tick_hz, device=self.dev)], -1)
        lab = self._labels(idx)
        rec = {"rgb": rgb, "ego": ego, "env": idx.to(torch.int16), "t": now[idx], "step": step[idx].to(torch.int32), **lab}
        for k, val in rec.items():
            self.buf.setdefault(k, []).append(val.detach().cpu().numpy())
        self.count += idx.numel()
        if sum(a.shape[0] for a in self.buf["rgb"]) >= self.shard_size:
            self._flush()

    def _flush(self):
        if not self.buf:
            return
        arrs = {k: np.concatenate(v) for k, v in self.buf.items()}
        path = os.path.join(self.out, f"shard_{self.shard:04d}.npz")
        np.savez_compressed(path, **arrs)
        print(f"[GPN-DATA] wrote {path}: {arrs['rgb'].shape[0]} samples (total {self.count})", flush=True)
        self.buf, self.shard = {}, self.shard + 1

    def close(self):
        self._flush()
        print(f"[GPN-DATA] done: {self.count} samples in {self.shard} shards -> {self.out}", flush=True)
