# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Shared physical camera and actor layout, without simulator imports.

The calibrated IMU frame is provisionally aligned with the body COM frame.
The detector is ideal: visibility is frustum visibility, not occlusion or a
measured detector success probability. Image points are distorted pixels.
"""

from pathlib import Path

import torch
import yaml

CALIBRATION = (
    Path(__file__).parents[2]
    / "hardware/calibrations/aigp_drone691460/camchain-imucam_20260920.yaml"
)
PHYSICAL_OBSERVATION_SIZE = 39


class PhysicalStateHistory:
    """Causal root-state sampling, rounded back by at most one physics tick."""

    def __init__(self, num_envs: int, physics_dt_s: float, device: str) -> None:
        self.dt = physics_dt_s
        self.length = round(2.2 / physics_dt_s) + 1
        self.values = torch.zeros(self.length, num_envs, 13, device=device)
        self.rows = torch.arange(num_envs, device=device)
        self.pending_reset = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.index = 0

    def initialize_resets(self, state: torch.Tensor) -> None:
        self.values[:, self.pending_reset] = state[self.pending_reset][None]
        self.pending_reset[:] = False

    def record(self, state: torch.Tensor) -> None:
        self.values[self.index] = state
        self.index = (self.index + 1) % self.length

    def sample(
        self, age_s: torch.Tensor, current: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        delay = torch.ceil(age_s / self.dt).long()
        assert (delay >= 0).all() and (delay < self.length).all()
        past = self.values[(self.index - delay) % self.length, self.rows]
        return torch.where((delay == 0)[:, None], current, past), delay * self.dt


class PhysicalCamera:
    def __init__(self, device: str, dtype: torch.dtype = torch.float32) -> None:
        camera = yaml.safe_load(CALIBRATION.read_text())["cam0"]
        assert camera["camera_model"] == "pinhole"
        assert camera["distortion_model"] == "radtan"
        self.transform = torch.tensor(camera["T_cam_imu"], device=device, dtype=dtype)
        self.intrinsics = torch.tensor(camera["intrinsics"], device=device, dtype=dtype)
        self.distortion = torch.tensor(
            camera["distortion_coeffs"], device=device, dtype=dtype
        )
        self.resolution = torch.tensor(camera["resolution"], device=device, dtype=dtype)

    def project(self, points_body: torch.Tensor) -> torch.Tensor:
        """Body FLU points -> (..., [u,v,visible]); visible UV are in [-1,1]."""
        camera = points_body @ self.transform[:3, :3].T + self.transform[:3, 3]
        xy = camera[..., :2] / camera[..., 2:3].clamp_min(0.1)
        x, y = xy.unbind(-1)
        r2 = x.square() + y.square()
        k1, k2, p1, p2 = self.distortion.unbind()
        radial = 1 + k1 * r2 + k2 * r2.square()
        distorted = torch.stack(
            [
                x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x.square()),
                y * radial + p1 * (r2 + 2 * y.square()) + 2 * p2 * x * y,
            ],
            -1,
        )
        pixels = distorted * self.intrinsics[:2] + self.intrinsics[2:]
        uv = 2 * pixels / self.resolution - 1
        visible = (
            (camera[..., 2] > 0.1)
            & (uv.abs() <= 1).all(-1)
            & torch.isfinite(uv).all(-1)
        )
        return torch.cat(
            [torch.where(visible[..., None], uv, 0), visible[..., None].to(uv.dtype)],
            -1,
        )


def physical_actor_observation(
    gravity_body: torch.Tensor,
    gyro_body_rad_s: torch.Tensor,
    velocity_body_m_s: torch.Tensor,
    image_corners: torch.Tensor,
    sensor_age_s: torch.Tensor,
    previous_action: torch.Tensor,
) -> torch.Tensor:
    """39 dims: gravity3, gyro3, velocity3, 8*(u,v,valid), ages2, action4.

    Gravity is a unit vector. Gyro and velocity retain SI units; ages are
    seconds in camera/IMU order. Normalization belongs to the exported actor.
    """
    assert image_corners.shape[-2:] == (8, 3)
    observation = torch.cat(
        [
            gravity_body,
            gyro_body_rad_s,
            velocity_body_m_s,
            image_corners.flatten(-2),
            sensor_age_s,
            previous_action,
        ],
        -1,
    )
    assert observation.shape[-1] == PHYSICAL_OBSERVATION_SIZE
    return observation
