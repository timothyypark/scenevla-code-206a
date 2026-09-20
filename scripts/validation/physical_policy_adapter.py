# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""CPU observation/course adapter for actual SITL policy evaluation.

The policy gets the same ideal-estimator, calibrated-projection contract as
Isaac. Analytic OBB gate contact terminates trials; it does not solve impacts.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from drone_racer.dynamics.physical import PhysicalCommandContract, PhysicalCommands
from drone_racer.dynamics.physical_observations import (
    PhysicalCamera,
    PhysicalStateHistory,
    physical_actor_observation,
)
from drone_racer.utils.gate_crossing import opening_crossing

ROOT = Path(__file__).resolve().parents[2]
TRACK = ROOT / "drone_racer/tracks/aigp_handoff.yaml"


def rotation_wxyz(quaternion: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()


class PhysicalCourse:
    def __init__(self, track: Path = TRACK) -> None:
        self.contract = yaml.safe_load(track.read_text())
        gates = list(self.contract["gates"].values())
        self.centers = np.array([g["pos"] for g in gates], dtype=float)
        self.centers[:, 2] += 1.35
        self.rotations = Rotation.from_euler(
            "xyz", [[0, 0, g["yaw"]] for g in gates]
        ).as_matrix()
        self.stations = self.contract["course_stations"]
        self.alternatives = dict(self.contract["gate_alternatives"])
        self.required = self.stations * self.contract["laps_to_complete"]
        self.corner_offsets = np.array(
            [[0, -0.75, 0.75], [0, 0.75, 0.75], [0, 0.75, -0.75], [0, -0.75, -0.75]]
        )
        self.keypoints = (
            self.corner_offsets[None] @ self.rotations.transpose(0, 2, 1)
            + self.centers[:, None]
        )
        # These are the four collision cubes in gate_aigp.usda, relative to
        # the opening centre. The independent GPU integration test checks them.
        self.bar_centers = np.array(
            [[0, 0, -1.05], [0, 0, 1.05], [0, -1.05, 0], [0, 1.05, 0]]
        )
        self.bar_halves = np.array(
            [[0.13, 1.35, 0.3], [0.13, 1.35, 0.3], [0.13, 0.3, 0.75], [0.13, 0.3, 0.75]]
        )
        self.body_half = np.array([0.211, 0.243, 0.1])
        self.index = self.passed = 0
        self.complete = False

    def preferred(self, index: int, position: np.ndarray) -> int:
        choices = (
            [index, self.alternatives[index]] if index in self.alternatives else [index]
        )
        return min(
            choices, key=lambda i: float(np.square(self.centers[i] - position).sum())
        )

    def corners(self, position: np.ndarray) -> np.ndarray:
        indices = [
            self.preferred(self.index, position),
            self.preferred((self.index + 1) % self.stations, position),
        ]
        return self.keypoints[indices].reshape(8, 3)

    def advance(self, previous: np.ndarray, current: np.ndarray) -> bool:
        choices = (
            [self.index, self.alternatives[self.index]]
            if self.index in self.alternatives
            else [self.index]
        )
        crossed = False
        for index in choices:
            a = torch.from_numpy(
                (previous - self.centers[index]) @ self.rotations[index]
            )
            b = torch.from_numpy(
                (current - self.centers[index]) @ self.rotations[index]
            )
            _, through = opening_crossing(a, b, torch.tensor(0.75), torch.tensor(0.75))
            crossed |= bool(through)
        if crossed and self.passed < self.required:
            self.passed += 1
            self.index = (self.index + 1) % self.stations
        if self.passed >= self.required:
            x, y, yaw, width = self.contract["finish_line"]
            rotation = np.array(
                [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
            )
            a = np.append((previous[:2] - [x, y]) @ rotation, 0)
            b = np.append((current[:2] - [x, y]) @ rotation, 0)
            _, finish = opening_crossing(
                torch.from_numpy(a),
                torch.from_numpy(b),
                torch.tensor(width / 2),
                torch.tensor(float("inf")),
            )
            self.complete |= bool(finish)
        return crossed

    def contact(self, position: np.ndarray, rotation: np.ndarray) -> bool:
        nearby = np.flatnonzero(np.linalg.norm(self.centers - position, axis=1) < 2.5)
        for index in nearby:
            centre = (position - self.centers[index]) @ self.rotations[index]
            body_axes = self.rotations[index].T @ rotation
            # Separating axes: gate axes, body axes, all nine edge cross products.
            directions = np.concatenate(
                [
                    np.eye(3),
                    body_axes.T,
                    np.cross(np.eye(3)[:, None], body_axes.T[None]).reshape(9, 3),
                ]
            )
            body_radius = np.abs(directions @ body_axes) @ self.body_half
            distance = np.abs((centre - self.bar_centers) @ directions.T)
            bar_radius = self.bar_halves @ np.abs(directions).T
            if ((distance <= bar_radius + body_radius + 1e-10).all(axis=1)).any():
                return True
        return False


class PhysicalPolicyAdapter:
    def __init__(
        self,
        actor_path: Path,
        timing_role: str,
        seed: int,
        noise_std: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    ) -> None:
        self.actor = torch.jit.load(str(actor_path), map_location="cpu").eval()
        self.camera = PhysicalCamera("cpu")
        self.history = PhysicalStateHistory(1, 0.002, "cpu")
        self.commands = PhysicalCommands(PhysicalCommandContract(), "cpu")
        self.last_action = torch.zeros(1, 4)
        self.ages = np.zeros((4502, 2), dtype=np.float32)
        self.timing_source = "clean"
        if timing_role != "clean":
            root = ROOT / "calibrations/aigp_drone691460/sensor_timing"
            manifest = json.loads((root / "SOURCE.json").read_text())
            sources = [
                (name, value)
                for name, value in manifest["files"].items()
                if value["role"] == timing_role
            ]
            assert sources
            rng = np.random.default_rng(seed)
            name, source = sources[rng.integers(len(sources))]
            path = root / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
            with np.load(path) as data:
                start = int(rng.integers(len(data["age_s"]) - len(self.ages) + 1))
                self.ages[:] = data["age_s"][start : start + len(self.ages)]
            self.timing_source = f"{name}:{start}"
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
        age = self.ages[min(step, len(self.ages) - 1)]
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
