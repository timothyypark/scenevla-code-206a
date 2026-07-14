# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Pure tests for :mod:`model.dreamer_v3.wrapper` helpers (no ``dreamerv3`` / JAX)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import gymnasium as gym

from model.dreamer_v3 import wrapper as dv3w


def test_to_numpy_from_torch():
    t = torch.tensor([1.0, 2.0], dtype=torch.float32)
    out = dv3w._to_numpy(t)
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float32
    np.testing.assert_array_almost_equal(out, [1.0, 2.0])


def test_to_numpy_from_array():
    out = dv3w._to_numpy(np.array([3.0], dtype=np.float64))
    assert out.dtype == np.float32


def test_infer_vector_dim_box():
    env = gym.Env()
    env.observation_space = gym.spaces.Box(low=-1, high=1, shape=(20,), dtype=np.float32)
    assert dv3w._infer_vector_dim(env, 0) == 20


def test_infer_vector_dim_policy_key():
    env = gym.Env()
    env.observation_space = gym.spaces.Dict(
        {
            "policy": gym.spaces.Box(low=-1, high=1, shape=(7,), dtype=np.float32),
        }
    )
    assert dv3w._infer_vector_dim(env, 0) == 7


def test_infer_vector_dim_vectorized_box():
    env = gym.Env()
    env.observation_space = gym.spaces.Box(low=-1, high=1, shape=(4, 8), dtype=np.float32)
    assert dv3w._infer_vector_dim(env, 0) == 8


def test_policy_vector_from_policy_key():
    obs = {"policy": np.arange(5, dtype=np.float32)}
    v = dv3w._policy_vector(obs, 0)
    assert v.shape == (5,)
    np.testing.assert_array_equal(v, np.arange(5, dtype=np.float32))


def test_full_action_broadcasts_vectorized():
    env = gym.Env()
    env.action_space = gym.spaces.Box(low=-1, high=1, shape=(3, 4), dtype=np.float32)
    a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    full = dv3w._full_action(a, env, env_index=1)
    assert full.shape == (3, 4)
    np.testing.assert_array_equal(full[1], a)
    assert np.allclose(full[0], 0) and np.allclose(full[2], 0)
