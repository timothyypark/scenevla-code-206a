# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Weights & Biases helpers with separate *groups* for training, ROS bridge, and deployment.

Environment variables (see ``.env.example``)::

    WANDB_PROJECT           — project name (default: isaac-drone-racer)
    WANDB_ENTITY            — optional team/user
    WANDB_GROUP_TRAIN       — group for skrl training runs
    WANDB_GROUP_ROS         — group for ROS bridge + flightstack
    WANDB_GROUP_DEPLOY      — shared deployment / crash diagnostics (HF correlates)
"""

from __future__ import annotations

import os
from typing import Any, Literal

RunKind = Literal["train", "ros", "deploy"]


def _group_for_kind(kind: RunKind) -> str:
    defaults = {
        "train": "training",
        "ros": "ros_bridge",
        "deploy": "deployment_diagnostics",
    }
    env_keys = {
        "train": "WANDB_GROUP_TRAIN",
        "ros": "WANDB_GROUP_ROS",
        "deploy": "WANDB_GROUP_DEPLOY",
    }
    return os.environ.get(env_keys[kind], defaults[kind])


def _optional_dotenv() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore[import-untyped]
    except ImportError:
        return
    # Repo root: .../isaac_drone_racer_private/.env (this file: drone_racer/utils/)
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", ".."))
    for name in (".env", ".env.local"):
        path = os.path.join(root, name)
        if os.path.isfile(path):
            load_dotenv(path, override=False)


def init_wandb(
    kind: RunKind,
    *,
    job_type: str | None = None,
    name: str | None = None,
    config: dict[str, Any] | None = None,
    dir: str | os.PathLike[str] | None = None,
    resume: str | None = None,
) -> Any | None:
    """Initialize a W&B run, or return ``None`` if wandb is unavailable / disabled.

    Disabled when ``WANDB_DISABLED=1`` or ``WANDB_MODE=offline`` with no API key
    and package missing.
    """
    _optional_dotenv()
    if os.environ.get("WANDB_DISABLED", "").strip() in ("1", "true", "yes"):
        return None
    try:
        import wandb
    except ImportError:
        return None

    project = os.environ.get("WANDB_PROJECT", "isaac-drone-racer")
    entity = os.environ.get("WANDB_ENTITY") or None
    group = _group_for_kind(kind)
    kwargs: dict[str, Any] = {
        "project": project,
        "group": group,
        "job_type": job_type or kind,
    }
    if entity:
        kwargs["entity"] = entity
    if name:
        kwargs["name"] = name
    if config:
        kwargs["config"] = config
    if dir is not None:
        kwargs["dir"] = os.fspath(dir)
    if resume:
        kwargs["resume"] = resume

    run = wandb.init(**kwargs)
    return run


def init_wandb_ros(
    *,
    task: str | None = None,
    run_dir_wandb: str | os.PathLike[str] | None = None,
    extra_config: dict[str, Any] | None = None,
) -> Any | None:
    """Convenience: W&B run for :mod:`drone_racer.ros.interface_node`."""
    cfg = {"component": "ros_bridge", "task": task or ""}
    if extra_config:
        cfg.update(extra_config)
    return init_wandb(
        "ros",
        job_type="ros_bridge",
        config=cfg,
        dir=run_dir_wandb,
    )


def init_wandb_train(
    *,
    algorithm: str | None = None,
    task: str | None = None,
    run_dir_wandb: str | os.PathLike[str] | None = None,
) -> Any | None:
    """Convenience: W&B run for training entrypoints."""
    cfg = {"component": "train", "algorithm": algorithm or "", "task": task or ""}
    return init_wandb("train", job_type="train", config=cfg, dir=run_dir_wandb)


def init_wandb_deploy(
    *,
    suite: str = "deployment_test",
    run_dir_wandb: str | os.PathLike[str] | None = None,
) -> Any | None:
    """Shared group for crash/error telemetry used with HF deployment dataset."""
    return init_wandb(
        "deploy",
        job_type="eval",
        name=os.environ.get("WANDB_DEPLOY_RUN_NAME"),
        config={"suite": suite},
        dir=run_dir_wandb,
    )


def log_safe(run: Any | None, data: dict[str, Any], step: int | None = None) -> None:
    """``wandb.log`` if *run* is active."""
    if run is None:
        return
    try:
        import wandb

        wandb.log(data, step=step)
    except Exception:
        pass


def finish_safe(run: Any | None) -> None:
    if run is None:
        return
    try:
        import wandb

        wandb.finish()
    except Exception:
        pass
