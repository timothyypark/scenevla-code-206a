# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Tests for :mod:`drone_racer.utils.logger` (CSV logging and env metrics helper)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from drone_racer.utils.logger import CSVLogger, log


def test_csv_logger_rejects_missing_folder(tmp_path):
    missing = tmp_path / "nope"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        CSVLogger(str(missing))


def test_csv_logger_log_requires_1d_tensor(tmp_path):
    logger = CSVLogger(str(tmp_path))
    with pytest.raises(ValueError, match="shape"):
        logger.log({"a": torch.tensor(1.0)})
    with pytest.raises(ValueError, match="tensor"):
        logger.log({"a": "x"})


def test_csv_logger_appends_rows_and_dynamic_columns(tmp_path):
    logger = CSVLogger(str(tmp_path))
    logger.log({"a": torch.tensor([1.0])})
    logger.log({"a": torch.tensor([2.0]), "b": torch.tensor([3.0])})
    text = open(logger.file_path, encoding="utf-8").read()
    assert "a,b" in text.replace(" ", "") or "a,b" in text
    assert "1.0" in text and "2.0" in text and "3.0" in text


def test_csv_logger_save_requires_data(tmp_path):
    logger = CSVLogger(str(tmp_path))
    with pytest.raises(RuntimeError, match="initialized"):
        logger.save()


def test_csv_logger_save_calls_generate_plots(tmp_path):
    logger = CSVLogger(str(tmp_path))
    logger.log({"x": torch.tensor([0.0])})
    mock_gp = MagicMock()
    mock_mod = MagicMock()
    mock_mod.generate_plots = mock_gp
    with patch.dict(sys.modules, {"drone_racer.utils.plotter": mock_mod}):
        logger.save()
    mock_gp.assert_called_once()
    assert not logger.file_initialized


def test_log_env_metrics():
    env = SimpleNamespace(extras={})
    keys = ["r", "v"]
    value = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    log(env, keys, value)
    assert "metrics" in env.extras
    assert torch.equal(env.extras["metrics"]["r"], torch.tensor([1.0, 3.0]))
    assert torch.equal(env.extras["metrics"]["v"], torch.tensor([2.0, 4.0]))


def test_log_rejects_bad_keys():
    env = SimpleNamespace(extras={})
    with pytest.raises(TypeError):
        log(env, ("a",), torch.zeros(1, 1))
    with pytest.raises(ValueError):
        log(env, ["a", "b"], torch.zeros(1, 1))
