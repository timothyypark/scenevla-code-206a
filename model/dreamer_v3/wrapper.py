# Copyright (c) 2025, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Gymnasium → DreamerV3 ``embodied.Env`` adapter (vector observations).

DreamerV3 expects observation dicts with key ``vector`` plus ``reward``,
``is_first``, ``is_last``, ``is_terminal``, and action dicts with ``action``
plus ``reset``. Based on ``embodied/envs/from_gym.py`` but uses the Gymnasium
API. Use ``--num_envs 1`` for Dreamer training unless you add batching.
"""

from __future__ import annotations

import functools
from typing import Any

import gymnasium as gym
import numpy as np

OBS_KEY = "vector"
ACT_KEY = "action"


def _import_embodied():
    import elements  # noqa: WPS433 — runtime dep of dreamerv3
    import embodied

    return elements, embodied


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def _infer_vector_dim(env: gym.Env, env_index: int) -> int:
    """Vector length for one env slot from ``observation_space`` (no reset)."""
    space = env.observation_space
    if isinstance(space, gym.spaces.Dict):
        if "policy" in space.spaces:
            s = space.spaces["policy"]
        else:
            s = next(v for v in space.spaces.values() if isinstance(v, gym.spaces.Box))
    else:
        s = space
    if not isinstance(s, gym.spaces.Box):
        raise TypeError(f"Expected Box policy observation, got {type(s)}")
    shape = s.shape
    if len(shape) >= 2 and shape[0] > 1:
        return int(shape[-1])
    return int(np.prod(shape))


def _policy_vector(obs: Any, env_index: int) -> np.ndarray:
    """Extract a 1-D float32 policy observation for env slot ``env_index``."""
    if isinstance(obs, dict):
        if "policy" in obs:
            vec = _to_numpy(obs["policy"])
        elif OBS_KEY in obs:
            vec = _to_numpy(obs[OBS_KEY])
        else:
            parts = []
            for k in sorted(obs.keys()):
                v = _to_numpy(obs[k])
                if v.ndim >= 2:
                    v = v[env_index]
                parts.append(v.reshape(-1))
            vec = np.concatenate(parts, axis=0).astype(np.float32)
    else:
        vec = _to_numpy(obs)
        if vec.ndim >= 2:
            vec = vec[env_index]
        vec = vec.reshape(-1).astype(np.float32)
    return vec


def _full_action(a: np.ndarray, env: gym.Env, env_index: int) -> Any:
    """Broadcast single-env action to Isaac vectorized action if needed."""
    space = env.action_space
    if isinstance(space, gym.spaces.Box) and len(space.shape) >= 2 and space.shape[0] > 1:
        n = space.shape[0]
        out = np.zeros((n, space.shape[-1]), dtype=np.float32)
        out[env_index] = a.reshape(-1)
        return out
    return a.reshape(space.shape)


def make_dreamer_env(env: gym.Env, env_index: int = 0, action_repeat: int = 1):
    """Return an ``embodied.Env`` instance wrapping ``env`` for DreamerV3."""
    elements, embodied = _import_embodied()

    class _DreamerIsaacEnv(embodied.Env):
        def __init__(self, env_inner, idx: int, repeat: int):
            self._elements = elements
            self._env = env_inner
            self._env_index = int(idx)
            self._action_repeat = max(1, int(repeat))
            self._done = True
            self._info: dict = {}

        @property
        def env(self):
            return self._env

        @functools.cached_property
        def obs_space(self):
            el = self._elements
            dim = _infer_vector_dim(self._env, self._env_index)
            return {
                OBS_KEY: el.Space(np.float32, (dim,), -np.inf, np.inf),
                "reward": el.Space(np.float32, ()),
                "is_first": el.Space(bool, ()),
                "is_last": el.Space(bool, ()),
                "is_terminal": el.Space(bool, ()),
            }

        @functools.cached_property
        def act_space(self):
            el = self._elements
            space = self._env.action_space
            if not isinstance(space, gym.spaces.Box):
                raise NotImplementedError(f"Unsupported action space: {space}")
            shape = space.shape
            if len(shape) >= 2 and shape[0] > 1:
                adim = int(shape[-1])
                low = np.broadcast_to(space.low[self._env_index], (adim,))
                high = np.broadcast_to(space.high[self._env_index], (adim,))
            else:
                adim = int(np.prod(shape))
                low = np.broadcast_to(space.low, (adim,))
                high = np.broadcast_to(space.high, (adim,))
            return {
                ACT_KEY: el.Space(np.float32, (adim,), low.astype(np.float32), high.astype(np.float32)),
                "reset": el.Space(bool, (), 0, 2),
            }

        def step(self, action):
            if action["reset"] or self._done:
                self._done = False
                obs, _info = self._env.reset()
                self._info = dict(_info or {})
                return self._obs(obs, 0.0, is_first=True)
            act = action[ACT_KEY]
            act_full = _full_action(np.asarray(act, dtype=np.float32), self._env, self._env_index)
            obs, reward, term, trunc, info = self._env.step(act_full)
            self._info = dict(info or {})
            self._done = bool(term or trunc)
            is_terminal = bool(self._info.get("is_terminal", term))
            return self._obs(obs, float(reward), is_last=self._done, is_terminal=is_terminal)

        def _obs(self, obs, reward, is_first=False, is_last=False, is_terminal=False):
            vec = _policy_vector(obs, self._env_index)
            return {
                OBS_KEY: vec,
                "reward": np.float32(reward),
                "is_first": bool(is_first),
                "is_last": bool(is_last),
                "is_terminal": bool(is_terminal),
            }

        def close(self):
            try:
                self._env.close()
            except Exception:
                pass

    return _DreamerIsaacEnv(env, env_index, action_repeat)


# Back-compat name used by training script
def DreamerV3Wrapper(env: gym.Env, env_index: int = 0, action_repeat: int = 1):
    return make_dreamer_env(env, env_index, action_repeat)
