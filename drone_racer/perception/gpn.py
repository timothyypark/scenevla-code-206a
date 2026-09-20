# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""GatePoseNet-MG (the team's temporal multi-gate perception net) in the Isaac loop.

The model is shared under ``perception/models``
(``gateposenet_mg_synth_isaac_baseline_0907``: RGB, 1.93 M params, trained on
synthetic + Isaac frames for the AI-GP camera -- 640x360, fx=fy=320, cx=320,
cy=180, i.e. our ``AIGP_CAMERA``, so our rendered FPV frames are its native
input). ``model.step(image, ego, h)`` per frame; ``image`` RGB/255 resized to
320x192 with area interpolation, no normalisation; ``ego`` = camera-optical
``[v (3), w (3), dt]``; ``h`` a (128, 12, 20) ConvGRU state carried frame to
frame. Outputs are per query (8 gate instances): presence, target, OUTER corners
TL/TR/BR/BL image-normalised (defined off-screen), centre, position (camera
optical metres), R_cam_gate, visible fraction, masks.

Unlike the detector + map pipeline it needs no map, no ego POSITION and no
association: the ConvGRU carries each gate through blind frames from ego
MOTION alone, which is the quantity the VIO estimates well.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn.functional as F

PKG_DIR = Path(os.environ.get("GPN_PKG_DIR", Path(__file__).parent))
OPTICAL_FROM_GL = torch.tensor(
    [1.0, -1.0, -1.0]
)  # our camera frame is +X right, +Y up, -Z fwd


class GatePoseNetRunner:
    """One GPU copy of GatePoseNet-MG with a per-environment recurrent state."""

    def __init__(
        self, num_envs: int, device, pkg_dir: Path = PKG_DIR, fp16: bool = False
    ):
        import yaml

        from drone_racer.perception.models.gatepose import GatePoseNetMG

        directory = Path(pkg_dir)
        cfg = yaml.safe_load((directory / "gatepose.yaml").read_text())["model"]
        weights = directory / "model.pt"
        assert weights.is_file(), f"GatePoseNet weights missing: {weights}"
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        extra = {
            k: cfg[k]
            for k in ("temporal_highres", "multiscale_memory", "mask_stride")
            if k in cfg
        }
        net = GatePoseNetMG(
            in_channels=cfg["in_channels"],
            channels=tuple(cfg["base_channels"]),
            width_factor=cfg["width_factor"],
            n_queries=cfg["n_queries"],
            d_model=cfg["d_model"],
            n_dec_layers=cfg["n_dec_layers"],
            n_heads=cfg["n_heads"],
            **extra,
        )
        state = (
            ck.get("model", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
        )
        net.load_state_dict(state, strict=True)
        self.device = torch.device(device)
        self.net = net.to(self.device).eval()
        self.fp16 = fp16
        if fp16:
            self.net = self.net.half()
        dtype = torch.half if fp16 else torch.float
        h0 = self.net.init_hidden(num_envs, (192, 320), device=self.device)
        # one (128, 12, 20) state, or a tuple with the far-gate (64, 24, 40) state as well
        self.h = (
            tuple(t.to(dtype) for t in h0) if isinstance(h0, tuple) else h0.to(dtype)
        )
        self.out = None  # last outputs for every env (held between ticks)

    @torch.no_grad()
    def step(
        self,
        frames_bhwc: torch.Tensor,
        ego: torch.Tensor,
        idx: torch.Tensor,
        reset: torch.Tensor,
    ) -> dict:
        """Advance the envs ``idx`` by one camera frame; returns the full held output dict.

        ``frames_bhwc`` uint8 (B, H, W, 3|4) for ALL envs; ``ego`` (B, 7) camera-optical
        [v, w, dt]; ``reset`` (B,) bool -- zero the state of envs that just reset.
        """
        if reset.any():
            for t in self.h if isinstance(self.h, tuple) else (self.h,):
                t[reset] = 0.0
        if idx.numel() > 0:
            x = frames_bhwc[idx, ..., :3].permute(0, 3, 1, 2).float().div_(255.0)
            x = F.interpolate(x, size=(192, 320), mode="area")
            e = ego[idx].float()
            if self.fp16:
                x, e = x.half(), e.half()
            h_in = (
                tuple(t[idx] for t in self.h)
                if isinstance(self.h, tuple)
                else self.h[idx]
            )
            out, h = self.net.step(x, e, h_in)
            if isinstance(self.h, tuple):
                for t, new in zip(self.h, h):
                    t[idx] = new
            else:
                self.h[idx] = h
            if self.out is None:
                n = frames_bhwc.shape[0]
                self.out = {
                    k: torch.zeros(
                        (n,) + tuple(v.shape[1:]), device=self.device, dtype=torch.float
                    )
                    for k, v in out.items()
                    if k != "mask_logit"
                }
            for k, v in out.items():
                if k in self.out:
                    self.out[k][idx] = v.float()
        return self.out


def camera_optical_ego(
    env, r_bc: torch.Tensor, dt: float, vel_b: torch.Tensor | None = None
) -> torch.Tensor:
    """(B, 7) camera-optical [v, w, dt] from the robot's body-frame velocities.

    ``r_bc`` is our body->camera rotation (``p_cam = p_body @ r_bc``, camera frame
    +X right, +Y up, -Z forward); the optical frame flips Y and Z. ``vel_b`` lets
    the caller pass a noisy (VIO-estimate) velocity instead of the true one.
    """
    robot = env.scene["robot"]
    v_b = robot.data.root_lin_vel_b if vel_b is None else vel_b
    w_b = robot.data.root_ang_vel_b
    flip = OPTICAL_FROM_GL.to(v_b.device)
    v = (v_b @ r_bc) * flip
    w = (w_b @ r_bc) * flip
    dt_col = torch.full((v.shape[0], 1), float(dt), device=v.device)
    return torch.cat([v, w, dt_col], dim=-1)


def canonical_tltrbrbl(corners: torch.Tensor, *extra: torch.Tensor):
    """Reorder predicted corners into image TL, TR, BR, BL by angle about their centroid.

    GatePoseNet-MG's corner order is NOT image-canonical: its pose is defined
    modulo the square's D4 symmetry, and on our frames the raw order matches
    image TL/TR/BR/BL only after an arbitrary cyclic shift (probe, 2026-09-11:
    144 px ordered vs 33 px order-free median error). Sorting by
    ``atan2(v - v_c, u - u_c)`` (image v points down) yields TL(-135 deg),
    TR(-45), BR(45), BL(135) for any upright gate. ``extra`` tensors shaped
    (..., 4) or (..., 4, k) are permuted the same way.
    """
    c = corners.mean(dim=-2, keepdim=True)
    ang = torch.atan2(corners[..., 1] - c[..., 1], corners[..., 0] - c[..., 0])
    idx = ang.argsort(dim=-1)
    out = torch.gather(corners, -2, idx.unsqueeze(-1).expand_as(corners))
    rest = []
    for e in extra:
        if e.dim() == idx.dim():
            rest.append(torch.gather(e, -1, idx))
        else:
            rest.append(torch.gather(e, -2, idx.unsqueeze(-1).expand_as(e)))
    return (out, *rest) if rest else out
