# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""CPU observation/course adapter for actual SITL policy evaluation.

The policy gets the same ideal-estimator, calibrated-projection contract as
Isaac. Analytic OBB gate contact terminates trials; it does not solve impacts.
"""

from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from drone_racer.dynamics.physical import PhysicalCommandContract, PhysicalCommands
from drone_racer.dynamics.physical_observations import (
    PhysicalCamera,
    PhysicalStateHistory,
    physical_actor_observation,
)
from drone_racer.randomization.sensors import timing_window

ROOT = Path(__file__).resolve().parents[2]


def rotation_wxyz(quaternion: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()


class PhysicalPolicyAdapter:
    def __init__(
        self,
        actor_path: Path,
        timing_role: str,
        seed: int,
        noise_std: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        duration_s: float = 120.0,
    ) -> None:
        self.actor = torch.jit.load(str(actor_path), map_location="cpu").eval()
        self.camera = PhysicalCamera("cpu")
        self.history = PhysicalStateHistory(1, 0.002, "cpu")
        self.commands = PhysicalCommands(PhysicalCommandContract(), "cpu")
        self.last_action = torch.zeros(1, 4)
        self.timing_source, self.ages = timing_window(
            timing_role, round(duration_s / 0.02) + 2, seed
        )
        self.observation = torch.zeros(1, 39)
        self.raw_action = torch.zeros(1, 4)
        self.noise_std = torch.tensor(noise_std)
        assert (self.noise_std >= 0).all()
        self.seed = seed
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.stochastic = bool(self.noise_std.any())

    def reset(self, state: np.ndarray, hover_action: np.ndarray) -> None:
        self.generator.manual_seed(self.seed)
        self.history.pending_reset[:] = True
        self.history.initialize_resets(torch.tensor(state[None], dtype=torch.float32))
        self.last_action[:] = torch.from_numpy(hover_action)

    def record(self, state: np.ndarray) -> None:
        self.history.record(torch.tensor(state[None], dtype=torch.float32))

    def observe(
        self, state: np.ndarray, corners: np.ndarray, step: int
    ) -> torch.Tensor:
        current = torch.tensor(state[None], dtype=torch.float32)
        age = self.ages[step]
        camera, camera_age = self.history.sample(torch.tensor([age[0]]), current)
        imu, imu_age = self.history.sample(torch.tensor([age[1]]), current)
        camera_np, imu_np = camera[0].numpy(), imu[0].numpy()
        camera_rotation = rotation_wxyz(camera_np[3:7])
        imu_rotation = rotation_wxyz(imu_np[3:7])
        points = (corners - camera_np[:3]) @ camera_rotation
        image = self.camera.project(torch.tensor(points[None], dtype=torch.float32))
        gravity = torch.tensor(
            (np.array([0.0, 0.0, -1.0]) @ imu_rotation)[None], dtype=torch.float32
        )
        gyro = torch.tensor((imu_np[10:13] @ imu_rotation)[None], dtype=torch.float32)
        velocity = torch.tensor(
            (camera_np[7:10] @ camera_rotation)[None], dtype=torch.float32
        )
        return physical_actor_observation(
            gravity,
            gyro,
            velocity,
            image,
            torch.stack([camera_age, imu_age], -1),
            self.last_action,
        )

    def control(self, state: np.ndarray, corners: np.ndarray, step: int) -> list[int]:
        self.observation = self.observe(state, corners, step)
        with torch.inference_mode():
            self.raw_action.copy_(self.actor(self.observation))
            if self.stochastic:
                self.raw_action += self.noise_std * torch.randn(
                    self.raw_action.shape, generator=self.generator
                )
            assert torch.isfinite(self.raw_action).all()
            self.last_action.copy_(self.raw_action.clamp(-1, 1))
            rc = self.commands.action_to_rc(self.last_action)[0].tolist()
        return [*rc, 1800, 1000, 1000, 1000]
