"""Ordered course scoring, projection geometry, and physical frame contact."""

from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from drone_racer.randomization.gates import perturb_gate_poses
from hardware.archer_b2_profile import ARCHER_B2_HARDWARE
from maps.crossing import opening_crossing

TRACK = Path(__file__).with_name("aigp_costa_mesa_2lap_splits.yaml")


class PhysicalCourse:
    def __init__(self, track: Path = TRACK) -> None:
        self.contract = yaml.safe_load(track.read_text())
        gates = list(self.contract["gates"].values())
        self.centers = np.array([g["pos"] for g in gates], dtype=float)
        self.centers[:, 2] += 1.35
        self.rotations = Rotation.from_euler(
            "xyz", [[0, 0, g["yaw"]] for g in gates]
        ).as_matrix()
        self.stations = self.required = len(gates)
        self.virtual = np.array([g.get("virtual", False) for g in gates])
        self.half_width = float(self.contract["gate_inner_half_width"])
        self.half_height = float(self.contract["gate_inner_half_height"])
        self.yaws = np.array([g["yaw"] for g in gates])
        self.corner_offsets = np.array(
            [[0, -1, 1], [0, 1, 1], [0, 1, -1], [0, -1, -1]], dtype=float
        )
        self.corner_offsets *= [0, self.half_width, self.half_height]
        self.keypoints = (
            self.corner_offsets[None] @ self.rotations.transpose(0, 2, 1)
            + self.centers[:, None]
        )
        # These are the four collision cubes in Ben's Costa Mesa gate USD, relative to
        # the opening centre. The independent GPU integration test checks them.
        self.bar_centers = np.array(
            [[0, 0, -1.05], [0, 0, 1.05], [0, -1.05, 0], [0, 1.05, 0]]
        )
        self.bar_halves = np.array(
            [[0.13, 1.35, 0.3], [0.13, 1.35, 0.3], [0.13, 0.3, 0.75], [0.13, 0.3, 0.75]]
        )
        self.body_half = np.array(ARCHER_B2_HARDWARE.envelope_m) / 2
        self.index = self.passed = 0
        self.complete = False

    def randomize(
        self, seed: int, position_m: float, yaw_rad: float, scale_fraction: float
    ) -> None:
        """Sample from the survey each episode; keep timing lines and stacks intact.

        These bounds are explicit training assumptions, not estimates from bag
        pose errors. Geometry, projected corners and collision share this draw.
        """
        assert position_m >= 0 and yaw_rad >= 0 and 0 <= scale_fraction < 1
        gates = list(self.contract["gates"].values())
        bases = np.array([gate["pos"] for gate in gates], dtype=float)
        yaws = np.array([gate["yaw"] for gate in gates])
        origin = np.array([*self.contract["robot_init_pos"][:2], 0.0])
        quaternions = Rotation.from_euler("z", yaws[:, None]).as_quat()[:, [3, 0, 1, 2]]
        positions, orientations, _ = perturb_gate_poses(
            torch.from_numpy((bases - origin)[None]),
            torch.from_numpy(quaternions[None]),
            pos_bounds=((-position_m, position_m),) * 2 + ((0.0, 0.0),),
            yaw_bounds=(-yaw_rad, yaw_rad),
            scale_bounds=(1 - scale_fraction, 1 + scale_fraction),
            minimum_z=0,
            generator=torch.Generator().manual_seed(seed),
        )
        self.centers = positions[0].numpy() + origin
        self.centers[self.virtual] = bases[self.virtual]
        self.centers[:, 2] += 1.35
        quaternions[~self.virtual] = orientations[0].numpy()[~self.virtual]
        rotation = Rotation.from_quat(quaternions[:, [1, 2, 3, 0]])
        self.rotations = rotation.as_matrix()
        self.yaws = rotation.as_euler("xyz")[:, 2]
        self.keypoints = (
            self.corner_offsets[None] @ self.rotations.transpose(0, 2, 1)
            + self.centers[:, None]
        )
        self.index = self.passed = 0
        self.complete = False

    def corners(self, position: np.ndarray) -> np.ndarray:
        # Virtual timing planes are map navigation targets, not detected frames.
        indices = [self.index, min(self.index + 1, self.required - 1)]
        return self.keypoints[indices].reshape(8, 3)

    def advance(self, previous: np.ndarray, current: np.ndarray) -> bool:
        if self.complete:
            return False
        a = torch.from_numpy(
            (previous - self.centers[self.index]) @ self.rotations[self.index]
        )
        b = torch.from_numpy(
            (current - self.centers[self.index]) @ self.rotations[self.index]
        )
        _, through = opening_crossing(
            a, b, torch.tensor(self.half_width), torch.tensor(self.half_height)
        )
        if bool(through):
            self.passed += 1
            self.complete = self.index == self.required - 1
            self.index = min(self.index + 1, self.required - 1)
        return bool(through)

    def contact(self, position: np.ndarray, rotation: np.ndarray) -> bool:
        nearby = np.flatnonzero(
            (np.linalg.norm(self.centers - position, axis=1) < 2.5) & ~self.virtual
        )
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
