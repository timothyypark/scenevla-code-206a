# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Paired recording-latency replay and calibrated ideal gate measurements.

Attitude and velocity use ideal state at the sampled sensor time. This does
not claim an identified VIO/AHRS error distribution or detector performance.
Velocity uses camera age as an explicit camera-driven VIO timing hypothesis.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import numpy as np
import torch
from isaaclab.managers import ManagerTermBase, ObservationTermCfg

from drone_racer.dynamics.physical_observations import (
    PhysicalCamera,
    physical_actor_observation,
)
from drone_racer.mdp.commands import GateTargetingCommand
from drone_racer.mdp.physical_actions import PhysicalRateAction

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

TIMING_ROOT = Path(__file__).parents[2] / "calibrations/aigp_drone691460/sensor_timing"


class PhysicalObservations(ManagerTermBase):
    action: PhysicalRateAction
    command: GateTargetingCommand

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.camera = PhysicalCamera(env.device)
        action = env.action_manager.get_term("control_action")
        assert isinstance(action, PhysicalRateAction)
        self.action = action
        command = env.command_manager.get_term("target")
        assert isinstance(command, GateTargetingCommand)
        self.command = command
        self.mode = cfg.params["timing_role"]
        assert self.mode in ["clean", "train", "validation_stress", "reserved"]
        self.rows = torch.arange(env.num_envs, device=env.device)
        self.trace_index = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
        self.start = torch.zeros_like(self.trace_index)
        self.maximum_steps = round(env.cfg.episode_length_s / env.step_dt) + 2
        assert abs(env.step_dt - 0.02) < 1e-9
        manifest = json.loads((TIMING_ROOT / "SOURCE.json").read_text())
        selected = []
        for name, source in manifest["files"].items():
            if source["role"] != self.mode:
                continue
            path = TIMING_ROOT / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
            with np.load(path) as data:
                selected.append(torch.tensor(data["age_s"], device=env.device))
        if self.mode == "clean":
            selected = [torch.zeros(self.maximum_steps, 2, device=env.device)]
        assert selected and all(len(trace) >= self.maximum_steps for trace in selected)
        self.lengths = torch.tensor(
            [len(trace) for trace in selected], device=env.device
        )
        self.traces = torch.zeros(
            len(selected), int(self.lengths.max()), 2, device=env.device
        )
        for i, trace in enumerate(selected):
            self.traces[i, : len(trace)] = trace
        self.reset(self.rows)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        ids = (
            self.rows
            if env_ids is None
            else torch.as_tensor(env_ids, device=self.rows.device)
        )
        self.trace_index[ids] = torch.randint(
            len(self.traces), (len(ids),), device=self.rows.device
        )
        available = self.lengths[self.trace_index[ids]] - self.maximum_steps + 1
        self.start[ids] = (
            torch.rand(len(ids), device=self.rows.device) * available
        ).long()

    # ManagerTermBase uses *args; Isaac resolves these named parameters from cfg.
    def __call__(self, env: ManagerBasedRLEnv, timing_role: str) -> torch.Tensor:  # ty: ignore[invalid-method-override]
        assert timing_role == self.mode
        state = self.action.robot.data.root_state_w
        history = self.action.state_history
        history.initialize_resets(state)
        index = self.start + env.episode_length_buf.clamp(max=self.maximum_steps - 1)
        ages = self.traces[self.trace_index, index]
        camera_state, camera_age = history.sample(ages[:, 0], state)
        imu_state, imu_age = history.sample(ages[:, 1], state)
        corners_world = torch.cat(
            [
                self.command.target_gate_inner_corners_w,
                self.command.next_gate_inner_corners_w,
            ],
            1,
        )
        relative = corners_world - camera_state[:, None, :3]
        quat = camera_state[:, None, 3:7].expand(-1, 8, -1).reshape(-1, 4)
        body_points = math_utils.quat_apply_inverse(
            quat, relative.reshape(-1, 3)
        ).reshape(-1, 8, 3)
        image = self.camera.project(body_points)
        gravity = torch.zeros_like(imu_state[:, :3])
        gravity[:, 2] = -1
        gravity = math_utils.quat_apply_inverse(imu_state[:, 3:7], gravity)
        rate = math_utils.quat_apply_inverse(imu_state[:, 3:7], imu_state[:, 10:13])
        velocity = math_utils.quat_apply_inverse(
            camera_state[:, 3:7], camera_state[:, 7:10]
        )
        return physical_actor_observation(
            gravity,
            rate,
            velocity,
            image,
            torch.stack([camera_age, imu_age], -1),
            self.action.raw_actions,
        )
