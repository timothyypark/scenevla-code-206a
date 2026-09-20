"""Bundled student guidance actor driving the existing Betaflight simulation boundary."""

import json
from pathlib import Path

import numpy as np
import torch
from control.geometric import ControlCommand
from control.state import StateVector
from ml.runtime import ModelRuntime
from ml.transformer_contract import (
    build_guidance_observation,
    directed_crossing,
    guidance_command,
    project_keypoints,
    rasterize_gate_masks,
    swept_frame_collision,
)
from scipy.spatial.transform import Rotation

from flightstack_sim.scoring import Course
from flightstack_sim.start_pose import pad_yaw

DEFAULT_BUNDLE = (
    Path(__file__).resolve().parents[2]
    / "AIGP_main_flightstack_ck_dev/src/ml/models/costa_mesa_transformer/manifest.json"
)


class TransformerPilot:
    """Preserve the frozen actor contract; synthesize vision explicitly for simulation only."""

    def __init__(self, manifest: Path = DEFAULT_BUNDLE, device: str = "cpu") -> None:
        """Load a hash-checked actor and its own frozen course/calibration, without the training repo."""
        torch.set_num_threads(1)
        self.runtime = ModelRuntime(manifest, device)
        spec = self.runtime.spec
        if spec.output_contract != "cakeflight_guidance_v1" or spec.history_padding != "zeros":
            raise ValueError("Transformer simulation requires the frozen student guidance contract and zero padding")
        self.metadata = json.loads((manifest.parent / "contract.json").read_text())
        data = self.metadata["course"]
        gates = data["gates"]
        primary = [str(key) for key in data["lap_order"] if str(key) != str(data["start_element"])]
        self.names = [
            "/".join(key for key, gate in gates.items() if gate["lap_index"] == gates[name]["lap_index"])
            for name in primary
        ]
        keys = [*primary, "11b"]
        centres = np.array([gates[key]["pos"] for key in keys], dtype=float)
        if data.get("track_config_pos_is_bottom_middle", False):
            centres[:, 2] += data["gate_height"] / 2
        yaw = np.array([gates[key]["yaw"] for key in keys], dtype=float)
        normals = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros(len(yaw))))
        line = data["timing_line"][str(data["start_element"])]
        finish = np.array(line["pos"], dtype=float)
        finish[2] = 1.35
        finish_normal = np.array([np.cos(line["yaw"]), np.sin(line["yaw"]), 0])
        self.centres = self.tensor(np.vstack((centres[:10], finish)))
        self.normals = self.tensor(np.vstack((normals[:10], finish_normal)))
        self.frames = self.tensor(centres)[None]
        self.frame_rotations = self.tensor(Rotation.from_euler("z", yaw).as_matrix())[None]
        self.half_sizes = self.tensor([[0.75, 0.75]] * 10 + [[line["length_m"] / 2, 5.0]])
        self.start = np.asarray(data["robot_init_pos"], dtype=float)
        self.start_yaw = pad_yaw(self.start, centres[0])
        self.course = Course(
            np.vstack((centres, finish)),
            np.vstack((normals, finish_normal)),
            [*keys, "finish"],
            {11},
            np.array([0.75, 0.75]),
            np.array([1.35, 1.35]),
            [],
            float(data["gate_depth"]),
        )
        local = np.array(
            [
                [0, w, h]
                for width in (0.75, 1.35)
                for w, h in ((width, width), (-width, width), (-width, -width), (width, -width))
            ]
        )
        self.corners = self.tensor(
            local[None] @ Rotation.from_euler("z", yaw[:10]).as_matrix().transpose(0, 2, 1) + centres[:10, None]
        )
        camera = self.metadata["camera"]
        inverse = np.linalg.inv(np.asarray(camera["T_cam_imu"]))
        self.camera_rotation, self.camera_position = (
            self.tensor(inverse[:3, :3]),
            self.tensor(inverse[:3, 3]),
        )
        fx, fy, cx, cy = camera["intrinsics"]
        self.intrinsics = self.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        self.width, self.height = camera["resolution"]
        self.target = torch.zeros(1, dtype=torch.long)
        self.phase = torch.ones(1, dtype=torch.long)
        self.bypass = torch.ones(1)
        self.actions = torch.zeros(1, 4)
        self.previous_estimate: torch.Tensor | None = None
        self.previous_truth: torch.Tensor | None = None
        self.scored = 0
        self.events: list[dict] = []
        self.collisions: list[str] = []
        self.wrong_way = False
        self.finished = False
        self.success = False
        self.goal = self.start.copy()
        self.last_command = ControlCommand.zero()
        self.dt = 1.0 / spec.rate_hz
        # Compile/warm the inference path before firmware starts its watchdog.
        self.runtime.infer(np.zeros(413, dtype=np.float32))
        self.runtime.reset()

    @staticmethod
    def tensor(values: object) -> torch.Tensor:
        """Use the training contract's float32 arithmetic for observation and guidance tensors."""
        return torch.as_tensor(values, dtype=torch.float32)

    def evaluate(self, state: StateVector) -> None:
        """Score truth separately from estimated course progress, including the alternative upper opening."""
        current = self.tensor(state.position)[None]
        if self.previous_truth is not None and not self.finished:
            station = self.scored
            center, normal = (
                self.centres[station : station + 1],
                self.normals[station : station + 1],
            )
            width = self.half_sizes[station : station + 1, 0] - (0.0 if station == 10 else 0.30)
            height = self.half_sizes[station : station + 1, 1] - (0.0 if station == 10 else 0.30)
            passed, reverse = directed_crossing(self.previous_truth, current, center, normal, width, height)
            if station == 8:
                upper, upper_reverse = directed_crossing(
                    self.previous_truth,
                    current,
                    center + self.tensor([[0, 0, 2.7]]),
                    normal,
                    width,
                    height,
                )
                passed, reverse = passed | upper, reverse | upper_reverse
            collision = bool(
                swept_frame_collision(self.previous_truth, current, self.frames, self.frame_rotations, 0.30)[0]
            )
            if collision:
                self.collisions.append("gate_frame")
            if state.position[2] < 0.30:
                self.collisions.append("ground")
            self.wrong_way |= bool(reverse[0])
            if bool(passed[0]) and not self.collisions and not self.wrong_way:
                name = self.names[station] if station < 10 else "finish"
                self.events.append(
                    {
                        "target": station + 1,
                        "name": name,
                        "time_s": state.stamp,
                        "virtual": station == 10,
                    }
                )
                print(
                    f"[transformer] {name}: {min(station + 1, 10)}/10 gates at {state.stamp:.2f} s",
                    flush=True,
                )
                self.success = station == 10
                self.scored = min(station + 1, 10)
            self.finished = self.success or bool(self.collisions) or self.wrong_way
        self.previous_truth = current

    def compute(self, estimate: StateVector, truth: StateVector, force: np.ndarray, mass: float) -> ControlCommand:
        """Pack estimated navigation/analytic vision, infer guidance, and convert specific force to newtons."""
        self.evaluate(truth)
        if self.finished:
            return self.last_command
        position = self.tensor(estimate.position)[None]
        velocity = self.tensor(estimate.velocity)[None]
        rotation = self.tensor(Rotation.from_quat(np.roll(estimate.orientation, -1)).as_matrix())[None]
        if self.previous_estimate is not None:
            # The frozen training policy advances on an estimated plane with clearance,
            # independently of the truth scorer and physical aperture checks above.
            normal = self.normals[self.target]
            plane = self.centres[self.target] + normal * torch.where(self.target[:, None] < 10, 0.61, 0.0)
            passed, _ = directed_crossing(
                self.previous_estimate,
                position,
                plane,
                normal,
                self.tensor([0.93]),
                self.tensor([4.0]),
            )
            self.target = (self.target + passed.long()).clamp_max(10)
            delta = position - self.centres[self.target]
            normal = self.normals[self.target]
            positive = (delta * normal).sum(-1) > -0.8
            lateral = -normal[:, 1] * delta[:, 0] + normal[:, 0] * delta[:, 1]
            self.phase = torch.where(passed, torch.where(positive, 0, 1), self.phase)
            self.bypass = torch.where(passed, torch.where(lateral >= 0, 1.0, -1.0), self.bypass)
        camera_rotation = self.tensor(Rotation.from_quat(np.roll(truth.orientation, -1)).as_matrix())[None]
        vision = project_keypoints(
            self.corners[self.target.clamp_max(9)],
            self.tensor(truth.position)[None],
            camera_rotation,
            rotation_body_camera=self.camera_rotation,
            camera_position_body=self.camera_position,
            intrinsics=self.intrinsics,
            image_width=self.width,
            image_height=self.height,
        )
        uv = vision["uv"]
        front = vision["in_front"] & (self.target[:, None] < 10)
        valid = front & (uv >= 0).all(-1) & (uv <= 1).all(-1)
        mask, mask_valid = rasterize_gate_masks(uv, front, height=12, width=20)
        observation = build_guidance_observation(
            position_world=position,
            velocity_world=velocity,
            rotation_world_body=rotation,
            imu=self.tensor(np.r_[estimate.body_rates, force])[None],
            centers_world=self.centres,
            normals_world=self.normals,
            opening_half_sizes=self.half_sizes,
            target_station=self.target,
            phase=self.phase,
            bypass_side=self.bypass,
            previous_actions=self.actions,
            observation_ages=torch.zeros(1, 2),
            normalized_keypoints=torch.where(valid[..., None], 2 * uv - 1, 0),
            valid_points=valid,
            mask_valid=mask_valid,
            ring_mask=mask,
        )
        token = torch.cat((observation, torch.ones(1, 1)), -1)[0].numpy()
        self.actions = self.tensor(np.clip(self.runtime.infer(token), -1, 1))[None]
        command, goal = guidance_command(
            position,
            velocity,
            rotation,
            self.centres[self.target],
            self.normals[self.target],
            self.phase,
            self.bypass,
            self.actions,
        )
        self.phase = torch.where(((goal - position).norm(dim=-1) < 0.6) & (self.phase < 2), self.phase + 1, self.phase)
        self.previous_estimate = position
        self.goal = goal[0].numpy().astype(float)
        self.last_command = ControlCommand.body_rate(float(command[0, 3]) * mass, command[0, :3].numpy())
        return self.last_command

    def report(self) -> dict:
        """Expose firmware-run scoring with the frozen ten-opening competition semantics."""
        return {
            "passed": self.success and not self.collisions and not self.wrong_way,
            "targets_passed": len(self.events),
            "targets_required": 11,
            "physical_passes": sum(not event["virtual"] for event in self.events),
            "collisions": self.collisions,
            "wrong_way": self.wrong_way,
            "crossings": self.events,
            "vehicle_radius_m": 0.30,
            "policy_sha256": self.runtime.spec.sha256,
            "checkpoint_sha256": self.metadata["checkpoint_sha256"],
            "observations": (
                "estimated navigation plus instantaneous analytic gate keypoints/masks; no CNN or VIO process"
            ),
            "course": self.metadata["course"]["name"],
        }
