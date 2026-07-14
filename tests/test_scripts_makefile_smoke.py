# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Unit tests for :mod:`makefile_smoke` (tests/makefile_smoke.py)."""

from __future__ import annotations

import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from makefile_smoke import parse_phony_targets


def test_parse_phony_targets_finds_train_and_help():
    sample = """
.PHONY: help
help:
	@echo hi

.PHONY: train play
train:
	python train.py
"""
    names = parse_phony_targets(sample)
    assert "help" in names
    assert "train" in names
    assert "play" in names


def test_parse_phony_ignores_comments_and_blank():
    text = "# comment\n\n.PHONY: a\n"
    assert parse_phony_targets(text) == ["a"]


def test_parse_phony_matches_repo_makefile():
    root = Path(__file__).resolve().parent.parent
    makefile = (root / "Makefile").read_text(encoding="utf-8")
    names = parse_phony_targets(makefile)
    assert "smoke-makefile" in names
    assert "train-dreamer" in names
    assert "_check-flightstack" in names
    assert "ros2-import" in names
    assert "docker-lab-up" in names
    assert "docker-gpu-check" in names
