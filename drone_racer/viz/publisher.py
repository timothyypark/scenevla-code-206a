# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Publish a headless training run's poses to the viser pose bus.

A ``gymnasium`` wrapper rather than anything inside the env config, so it can
be inserted in the training script without the task knowing it exists, and so
it is a strict no-op when ``AIGP_VISER_BUS`` is unset — which is how it should
behave for every run nobody is watching.

Publishing is throttled: a training step at 4096 environments takes under a
millisecond of wall clock per env, a browser redraws at 60 Hz at best, and
copying the full pose set every step would tax the run for frames no one sees.
"""
from __future__ import annotations

import os

import gymnasium as gym

from .bus import PoseBusWriter


class ViserPosePublisher(gym.Wrapper):
    """Copy drone and gate poses to a shared-memory bus every ``every`` steps."""

    def __init__(self, env: gym.Env, bus_path: str, every: int = 4) -> None:
        super().__init__(env)
        unwrapped = env.unwrapped
        self._track = unwrapped.scene["track"]
        self._robot = unwrapped.scene["robot"]
        self._origins = unwrapped.scene.env_origins
        num_gates = self._track.data.object_link_pos_w.shape[1]
        self._writer = PoseBusWriter(bus_path, unwrapped.num_envs, num_gates)
        self._every = every
        self._step = 0
        print(f"[viser] publishing {unwrapped.num_envs} drones / {num_gates} gates "
              f"to {bus_path}", flush=True)

    def step(self, action):
        result = self.env.step(action)
        self._step += 1
        if self._step % self._every == 0:
            self._publish()
        return result

    def _publish(self) -> None:
        # Gates are published from environment 0 only: with env_spacing=0 every
        # environment overlays the same course, and drawing 4096 copies of a
        # randomized track would bury the drones in gates.
        origin = self._origins[0]
        self._writer.publish(
            drone_pos=(self._robot.data.root_pos_w - self._origins).cpu().numpy(),
            drone_quat=self._robot.data.root_quat_w.cpu().numpy(),
            gate_pos=(self._track.data.object_link_pos_w[0] - origin).cpu().numpy(),
            gate_quat=self._track.data.object_quat_w[0].cpu().numpy(),
            reward=self.env.unwrapped.reward_buf.cpu().numpy(),
            step=self._step,
        )


def maybe_wrap(env: gym.Env) -> gym.Env:
    """Wrap only when ``AIGP_VISER_BUS`` names a bus path."""
    bus_path = os.environ.get("AIGP_VISER_BUS")
    if not bus_path:
        return env
    return ViserPosePublisher(env, bus_path)
