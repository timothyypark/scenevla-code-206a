# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

from __future__ import annotations

from drone_racer.utils.run_output import create_run_layout, ensure_run_subdirs, export_run_env


def test_create_run_layout_creates_subdirs(tmp_path):
    paths = create_run_layout(base=tmp_path, stamp="test_stamp", mkdirs=True)
    assert paths.root == tmp_path / "test_stamp"
    assert paths.logs.is_dir()
    assert paths.wandb.is_dir()
    assert paths.checkpoints.is_dir()
    assert paths.videos.is_dir()
    assert paths.evals.is_dir()
    assert paths.data.is_dir()


def test_ensure_run_subdirs_explicit_root(tmp_path):
    run = tmp_path / "myrun"
    paths = ensure_run_subdirs(run, mkdirs=True)
    assert paths.root == run.resolve()
    assert (run / "logs").is_dir()


def test_export_run_env():
    from pathlib import Path

    from drone_racer.utils.run_output import RunPaths

    p = RunPaths(
        root=Path("/tmp/r"),
        logs=Path("/tmp/r/logs"),
        wandb=Path("/tmp/r/wandb"),
        checkpoints=Path("/tmp/r/ckpt"),
        videos=Path("/tmp/r/v"),
        evals=Path("/tmp/r/e"),
        data=Path("/tmp/r/d"),
    )
    env = export_run_env(p, {})
    assert env["ISAAC_RUN_DIR"] == "/tmp/r"
    assert env["WANDB_DIR"] == "/tmp/r/wandb"
