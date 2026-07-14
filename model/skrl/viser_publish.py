# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Stream live per-env drone poses from a headless training run to a viser
viewer, with zero RTX rendering cost (the GaussGym pattern: physics in Isaac,
visualization elsewhere).

A thin ``gymnasium.Wrapper`` reads the robot root state after each step and
publishes ``(num_envs, …)`` poses to a shared-memory pose bus. The viewer
(``gsplat_map.viser_viz --swarm <bus>``) renders every env's drone overlaid on
the reconstructed splat map, live. Enabled only when ``AIGP_VISER_BUS`` is set,
so normal training is untouched.

Usage::

    AIGP_VISER_BUS=/dev/shm/aigp_swarm.bus \
    PYTHONPATH=$PWD/scripts:/path/to/isaac-gsplat-map \
      python model/skrl/train.py --task Isaac-Drone-Racer-Q1-106B-v7 --headless
"""

from __future__ import annotations

import os

import gymnasium as gym


def maybe_wrap_viser(env):
    """Wrap ``env`` with the pose publisher iff ``AIGP_VISER_BUS`` is set."""
    bus = os.environ.get("AIGP_VISER_BUS")
    if not bus:
        return env
    every = int(os.environ.get("AIGP_VISER_EVERY", "2"))
    try:
        return _ViserPosePublisher(env, bus, publish_every=every)
    except Exception as exc:  # never let visualization break training
        print(f"[viser_publish] disabled ({exc})")
        return env


class _ViserPosePublisher(gym.Wrapper):
    """Publish robot root pose (map frame) + episodic-return scalar each step."""

    def __init__(self, env, bus_path: str, publish_every: int = 2):
        super().__init__(env)
        from gsplat_map.live_bus import PoseBusWriter

        base = env.unwrapped
        self._robot = base.scene["robot"]
        self._origins = base.scene.env_origins  # (N,3); zero when env_spacing=0
        self._writer = PoseBusWriter(bus_path, base.num_envs)
        self._every = max(1, publish_every)
        self._step = 0
        print(f"[viser_publish] streaming {base.num_envs} envs -> {bus_path}")

    def step(self, action):
        out = self.env.step(action)
        self._step += 1
        if self._step % self._every == 0:
            self._publish()
        return out

    def _publish(self):
        d = self._robot.data
        pos = (d.root_pos_w - self._origins).detach().cpu().numpy()
        quat = d.root_quat_w.detach().cpu().numpy()  # wxyz
        scal = None
        rb = getattr(self.env.unwrapped, "reward_buf", None)
        if rb is not None:
            scal = rb.detach().cpu().numpy()
        self._writer.publish(pos, quat, scal, step=self._step)
