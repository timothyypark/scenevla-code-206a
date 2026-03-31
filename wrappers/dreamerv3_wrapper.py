# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""DreamerV3 environment wrapper for IsaacLab gymnasium envs.

Translates IsaacLab's batched gymnasium interface (GPU tensors, terminated/
truncated booleans) into DreamerV3's ``embodied.Env`` format (CPU numpy,
is_first/is_last/is_terminal flags).

Observation space (16D):
  [pos(3), quat_wxyz(4), lin_vel_b(3), ang_vel_b(3), target_pos_b(3)]

Action space (4D):
  [FL, FR, RR, RL] motor commands in [-1, 1]

The wrapper drops ``last_action`` from observations because the RSSM
conditions on previous actions internally.

Usage::

    import gymnasium as gym
    from wrappers.dreamerv3_wrapper import DreamerV3Wrapper

    gym_env = gym.make("DroneRacer-v0", cfg=env_cfg)
    dreamer_env = DreamerV3Wrapper(gym_env, env_index=0)
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import embodied
except ImportError:
    embodied = None


# Observation layout (16D) — matches Isaac Sim RL training.
OBS_DIM = 16
ACTION_DIM = 4


class DreamerV3Wrapper:
    """Wrap an IsaacLab gymnasium env to DreamerV3's embodied.Env protocol.

    DreamerV3 expects single-env interaction (not batched), so ``env_index``
    selects which parallel environment to expose.  For multi-env training,
    instantiate one wrapper per env index and pass them to DreamerV3's
    ``embodied.envs.Parallel`` or ``Damy`` driver.

    Parameters
    ----------
    env : gymnasium.Env
        IsaacLab gymnasium environment (may return GPU tensors).
    env_index : int
        Which sub-environment in the batch to expose (default 0).
    action_repeat : int
        Number of times to repeat each action (default 1).
    """

    def __init__(self, env, env_index: int = 0, action_repeat: int = 1) -> None:
        self._env = env
        self._env_index = env_index
        self._action_repeat = action_repeat
        self._done = True  # Force reset on first step.

    # ── embodied.Env protocol ───────────────────────────────────────

    @property
    def obs_space(self) -> dict:
        """Return observation space in embodied format."""
        if embodied is not None:
            return {
                "vector": embodied.Space(np.float32, (OBS_DIM,)),
                "reward": embodied.Space(np.float32),
                "is_first": embodied.Space(bool),
                "is_last": embodied.Space(bool),
                "is_terminal": embodied.Space(bool),
            }
        # Fallback dict when embodied is not installed (testing).
        return {
            "vector": {"dtype": np.float32, "shape": (OBS_DIM,)},
            "reward": {"dtype": np.float32, "shape": ()},
            "is_first": {"dtype": bool, "shape": ()},
            "is_last": {"dtype": bool, "shape": ()},
            "is_terminal": {"dtype": bool, "shape": ()},
        }

    @property
    def act_space(self) -> dict:
        """Return action space in embodied format."""
        if embodied is not None:
            return {
                "action": embodied.Space(np.float32, (ACTION_DIM,), low=-1.0, high=1.0),
                "reset": embodied.Space(bool),
            }
        return {
            "action": {"dtype": np.float32, "shape": (ACTION_DIM,), "low": -1.0, "high": 1.0},
            "reset": {"dtype": bool, "shape": ()},
        }

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        """Execute one environment step.

        Parameters
        ----------
        action : dict
            Must contain ``"action"`` (np.ndarray of shape (4,)) and
            optionally ``"reset"`` (bool).

        Returns
        -------
        dict
            Observation dict with keys: vector, reward, is_first, is_last,
            is_terminal.
        """
        if action.get("reset", False) or self._done:
            return self._reset()

        act_np = np.asarray(action["action"], dtype=np.float32)
        act_np = np.clip(act_np, -1.0, 1.0)

        total_reward = 0.0
        for _ in range(self._action_repeat):
            obs_tensor, reward, terminated, truncated, info = self._env.step(
                self._to_env_action(act_np)
            )
            total_reward += self._extract_scalar(reward)
            if self._extract_bool(terminated) or self._extract_bool(truncated):
                break

        is_terminal = self._extract_bool(terminated)
        is_last = is_terminal or self._extract_bool(truncated)
        self._done = is_last

        return {
            "vector": self._extract_obs(obs_tensor),
            "reward": np.float32(total_reward),
            "is_first": False,
            "is_last": is_last,
            "is_terminal": is_terminal,
        }

    def _reset(self) -> dict[str, Any]:
        """Reset the environment and return the first observation."""
        obs_tensor, info = self._env.reset()
        self._done = False
        return {
            "vector": self._extract_obs(obs_tensor),
            "reward": np.float32(0.0),
            "is_first": True,
            "is_last": False,
            "is_terminal": False,
        }

    def close(self) -> None:
        """Close the underlying environment."""
        self._env.close()

    # ── Tensor conversion helpers ───────────────────────────────────

    def _to_numpy(self, tensor_or_array) -> np.ndarray:
        """Convert a GPU tensor or numpy array to CPU numpy."""
        if hasattr(tensor_or_array, "cpu"):
            return tensor_or_array.detach().cpu().numpy()
        return np.asarray(tensor_or_array)

    def _extract_obs(self, obs) -> np.ndarray:
        """Extract the 16D observation vector for this env index.

        Handles both batched tensors of shape (num_envs, obs_dim) and
        single-env tensors of shape (obs_dim,).
        """
        obs_np = self._to_numpy(obs)
        if obs_np.ndim >= 2:
            obs_np = obs_np[self._env_index]
        # Truncate to 16D (drop last_action if the env appends it).
        return obs_np[:OBS_DIM].astype(np.float32).copy()

    def _extract_scalar(self, value) -> float:
        """Extract a scalar float from a batched reward tensor."""
        arr = self._to_numpy(value)
        if arr.ndim >= 1:
            return float(arr[self._env_index])
        return float(arr)

    def _extract_bool(self, value) -> bool:
        """Extract a boolean from a batched terminated/truncated tensor."""
        arr = self._to_numpy(value)
        if arr.ndim >= 1:
            return bool(arr[self._env_index])
        return bool(arr)

    def _to_env_action(self, action: np.ndarray):
        """Convert a single-env action to the batched format the env expects.

        IsaacLab envs expect shape (num_envs, action_dim). We create a
        zero-action batch and fill in our env index.
        """
        try:
            import torch

            num_envs = getattr(self._env, "num_envs", 1)
            device = getattr(self._env, "device", "cpu")
            batch = torch.zeros(num_envs, ACTION_DIM, device=device)
            batch[self._env_index] = torch.from_numpy(action).to(device)
            return batch
        except ImportError:
            return action.reshape(1, -1)


class DreamerV3BatchedWrapper:
    """Expose all parallel sub-environments as a list of DreamerV3Wrappers.

    Convenience class for ``embodied.envs.Parallel``.

    Parameters
    ----------
    env : gymnasium.Env
        IsaacLab batched gymnasium environment.
    num_envs : int
        Number of parallel environments in the batch.
    action_repeat : int
        Number of times to repeat each action (default 1).
    """

    def __init__(self, env, num_envs: int, action_repeat: int = 1) -> None:
        self._env = env
        self.envs = [
            DreamerV3Wrapper(env, env_index=i, action_repeat=action_repeat)
            for i in range(num_envs)
        ]

    def __len__(self) -> int:
        return len(self.envs)

    def __getitem__(self, index: int) -> DreamerV3Wrapper:
        return self.envs[index]

    def close(self) -> None:
        self._env.close()
