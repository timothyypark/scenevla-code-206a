# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Shared YAML → embodied.Config construction for DreamerV3 train/play."""

from __future__ import annotations

import os
from pathlib import Path

import yaml


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_dreamer_yaml(config_path: str | None) -> dict:
    if config_path is None:
        config_path = str(repo_root() / "tasks" / "drone_racer" / "agents" / "dreamerv3_cfg.yaml")
    config_path = os.path.abspath(config_path)
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"DreamerV3 config not found: {config_path}")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    print(f"[INFO] Loaded DreamerV3 config from: {config_path}")
    return cfg


def build_dreamer_config(cfg: dict, logdir: str, steps: int, seed: int):
    import dreamerv3
    from dreamerv3 import embodied

    config = embodied.Config(dreamerv3.configs["defaults"])
    config = config.update(dreamerv3.configs[cfg.get("model_size", "12m")])

    config = config.update({
        "logdir": logdir,
        "seed": seed,
        "run": {
            "steps": steps,
            "train_ratio": cfg.get("train_ratio", 128),
            "log_every": cfg.get("log_every", 1000),
            "eval_every": cfg.get("eval_every", 10000),
            "save_every": cfg.get("save_every", 50000),
        },
        "batch_size": cfg.get("batch_size", 16),
        "batch_length": cfg.get("batch_length", 64),
        "replay_context": cfg.get("replay_context", 16),
        "replay_size": cfg.get("replay_size", 1_000_000),
        "imag_horizon": cfg.get("imag_horizon", 15),
        "model_lr": cfg.get("model_lr", 1e-4),
        "actor_lr": cfg.get("actor_lr", 3e-5),
        "critic_lr": cfg.get("critic_lr", 3e-5),
        "opt_eps": cfg.get("opt_eps", 1e-8),
        "grad_clip": cfg.get("grad_clip", 1000.0),
        "kl_free": cfg.get("kl_free", 1.0),
        "actor_entropy": cfg.get("actor_entropy", 3e-4),
        "slow_target_update": cfg.get("slow_target_update", 0.02),
        "slow_target_fraction": cfg.get("slow_target_fraction", 0.95),
        "return_lambda": cfg.get("return_lambda", 0.95),
        "prefill": cfg.get("prefill", 5000),
        "encoder": {
            "mlp_keys": cfg.get("encoder", {}).get("mlp_keys", "vector"),
            "mlp_layers": cfg.get("encoder", {}).get("mlp_layers", 2),
            "mlp_units": cfg.get("encoder", {}).get("mlp_units", 512),
        },
        "decoder": {
            "mlp_keys": cfg.get("decoder", {}).get("mlp_keys", "vector"),
            "mlp_layers": cfg.get("decoder", {}).get("mlp_layers", 2),
            "mlp_units": cfg.get("decoder", {}).get("mlp_units", 512),
        },
    })

    return config
