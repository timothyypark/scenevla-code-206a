# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Timestamped run directories under ``output/<run_datetime>/``.

Layout::

    output/2026-04-02_14-30-00/
        logs/
        wandb/
        checkpoints/
        videos/
        evals/
        data/          # optional datagen / datasets
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


def default_run_stamp() -> str:
    """UTC-safe local timestamp suitable for directory names."""
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


@dataclass(frozen=True)
class RunPaths:
    """Absolute paths for a single experiment or deployment run."""

    root: Path
    logs: Path
    wandb: Path
    checkpoints: Path
    videos: Path
    evals: Path
    data: Path

    def as_dict(self) -> dict[str, Path]:
        return {
            "root": self.root,
            "logs": self.logs,
            "wandb": self.wandb,
            "checkpoints": self.checkpoints,
            "videos": self.videos,
            "evals": self.evals,
            "data": self.data,
        }


def create_run_layout(
    base: str | os.PathLike[str] = "output",
    stamp: str | None = None,
    *,
    mkdirs: bool = True,
) -> RunPaths:
    """Create ``output/<stamp>/{logs,wandb,checkpoints,videos,evals,data}``.

    Args:
        base: Parent directory (often repo ``output``).
        stamp: Subfolder name; default :func:`default_run_stamp`.
        mkdirs: When True, create all directories.

    Returns:
        :class:`RunPaths` with resolved absolute paths.
    """
    base_path = Path(base).resolve()
    sub = stamp if stamp is not None else default_run_stamp()
    root = base_path / sub
    paths = RunPaths(
        root=root,
        logs=root / "logs",
        wandb=root / "wandb",
        checkpoints=root / "checkpoints",
        videos=root / "videos",
        evals=root / "evals",
        data=root / "data",
    )
    if mkdirs:
        for p in paths.as_dict().values():
            p.mkdir(parents=True, exist_ok=True)
    return paths


def ensure_run_subdirs(run_dir: str | os.PathLike[str], *, mkdirs: bool = True) -> RunPaths:
    """Ensure standard subdirectories exist under an explicit *run_dir*."""
    root = Path(run_dir).resolve()
    paths = RunPaths(
        root=root,
        logs=root / "logs",
        wandb=root / "wandb",
        checkpoints=root / "checkpoints",
        videos=root / "videos",
        evals=root / "evals",
        data=root / "data",
    )
    if mkdirs:
        for p in paths.as_dict().values():
            p.mkdir(parents=True, exist_ok=True)
    return paths


def export_run_env(paths: RunPaths, environ: dict[str, str] | None = None) -> dict[str, str]:
    """Return env updates so child processes use the same layout.

    Sets ``ISAAC_RUN_DIR``, ``WANDB_DIR``, and common training hints.
    """
    env = dict(environ) if environ is not None else {}
    root_s = str(paths.root)
    env.setdefault("ISAAC_RUN_DIR", root_s)
    env.setdefault("WANDB_DIR", str(paths.wandb))
    env.setdefault("CHECKPOINT_DIR", str(paths.checkpoints))
    return env
