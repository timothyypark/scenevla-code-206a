# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Tests for :mod:`model.dreamer_v3.config_helpers` (YAML + optional JAX config)."""

from __future__ import annotations

import pytest

from model.dreamer_v3.config_helpers import load_dreamer_yaml, repo_root


def test_repo_root_contains_makefile():
    root = repo_root()
    assert (root / "Makefile").is_file()
    assert (root / "tasks" / "drone_racer" / "agents" / "dreamerv3_cfg.yaml").is_file()


def test_load_dreamer_yaml_default():
    cfg = load_dreamer_yaml(None)
    assert isinstance(cfg, dict)
    assert "model_size" in cfg or "batch_size" in cfg or "logdir" in cfg


def test_load_dreamer_yaml_missing_file(tmp_path):
    p = tmp_path / "missing.yaml"
    with pytest.raises(FileNotFoundError):
        load_dreamer_yaml(str(p))


def test_build_dreamer_config_requires_dreamerv3(tmp_path):
    pytest.importorskip("dreamerv3")
    from model.dreamer_v3.config_helpers import build_dreamer_config

    cfg = load_dreamer_yaml(None)
    logdir = str(tmp_path / "dreamer_run")
    out = build_dreamer_config(cfg, logdir=logdir, steps=100, seed=0)
    assert out is not None
    flat = dict(out.flat)
    assert logdir in flat.values() or getattr(out, "logdir", None) == logdir
