#!/usr/bin/env python3
"""Summarize every local AIGP tape and PPO rollout into campaign calibration."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
LIVE = REPO.parent / "q2-bc-live" / "q2ppo" / "runs"
SIM_DATA = REPO.parent / "ai-grand-prix-simulation-qualifier-2" / "data"


def numbers(records: list[dict[str, Any]], key: str) -> np.ndarray:
    values = [record[key] for record in records if isinstance(record.get(key), int | float)]
    return np.asarray(values, dtype=float)


def summary(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"count": 0.0, "median": 0.0, "p05": 0.0, "p95": 0.0}
    return {
        "count": float(finite.size),
        "median": float(np.median(finite)),
        "p05": float(np.quantile(finite, 0.05)),
        "p95": float(np.quantile(finite, 0.95)),
    }


def load_jsonl() -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    files = list(LIVE.rglob("*.jsonl"))
    for path in files:
        for line in path.read_text(errors="ignore").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                metrics = item.get("metrics", item)
                if isinstance(metrics, dict):
                    records.append(metrics)
    return records, len(files)


def load_rollouts() -> tuple[dict[str, Any], int]:
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    rewards: list[np.ndarray] = []
    files = list(LIVE.rglob("trajectory_*.npz"))
    for path in files:
        with np.load(path) as data:
            if "observations" in data and data["observations"].ndim == 2:
                observations.append(data["observations"])
            if "actions" in data and data["actions"].ndim == 2:
                actions.append(data["actions"])
            if "rewards" in data:
                rewards.append(data["rewards"].reshape(-1))
    obs = np.concatenate(observations) if observations else np.empty((0, 33))
    act = np.concatenate(actions) if actions else np.empty((0, 4))
    rew = np.concatenate(rewards) if rewards else np.empty(0)
    return {
        "samples": int(obs.shape[0]),
        "observation_abs_p95": float(np.quantile(np.abs(obs), 0.95)) if obs.size else 0.0,
        "residual_action_abs_p95": float(np.quantile(np.abs(act), 0.95)) if act.size else 0.0,
        "reward": summary(rew),
    }, len(files)


def load_control_tapes() -> tuple[dict[str, Any], int]:
    candidates = [LIVE / "canonical_tape.csv", *SIM_DATA.rglob("control_log.csv")]
    rates: list[list[float]] = []
    thrust: list[float] = []
    periods: list[float] = []
    valid_files = 0
    for path in candidates:
        if not path.is_file():
            continue
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        required = {"act_roll_rate", "act_pitch_rate", "act_yaw_rate", "act_thrust"}
        if not rows or not required.issubset(rows[0]):
            continue
        valid_files += 1
        rates.extend([[float(row[key]) for key in sorted(required - {"act_thrust"})] for row in rows])
        thrust.extend(float(row["act_thrust"]) for row in rows)
        if "wall_time_ns" in rows[0]:
            wall = np.asarray([float(row["wall_time_ns"]) for row in rows])
            periods.extend((np.diff(wall) / 1e9).tolist())
    rate_array = np.asarray(rates, dtype=float)
    return {
        "samples": int(len(thrust)),
        "period_s": summary(np.asarray(periods, dtype=float)),
        "rate_abs": summary(np.abs(rate_array).reshape(-1)),
        "thrust": summary(np.asarray(thrust, dtype=float)),
    }, valid_files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "outputs/aigp_offline_profile.json")
    args = parser.parse_args()

    records, jsonl_files = load_jsonl()
    rollouts, rollout_files = load_rollouts()
    tapes, tape_files = load_control_tapes()
    metrics = {
        key: summary(numbers(records, key))
        for key in (
            "gates", "collisions", "detector_percent", "rate_corr_roll",
            "rate_corr_pitch", "rate_corr_yaw", "jitter_gyro", "jitter_velocity",
            "jitter_current_gate", "jitter_next_gate", "jitter_raw_action",
        )
    }
    detector = numbers(records, "detector_percent")
    metrics["detector_percent"] = summary(detector[detector > 0.0])
    profile = {
        "sources": {
            "jsonl_files": jsonl_files,
            "jsonl_records": len(records),
            "rollout_files": rollout_files,
            "control_tapes": tape_files,
        },
        "live_metrics": metrics,
        "failed_on_policy_rollouts": rollouts,
        "successful_control_tapes": tapes,
        "campaign_contract": {
            "policy_hz": 100,
            "action_latency_steps": [0, 2],
            "residual_action_bound": min(0.20, max(0.05, rollouts["residual_action_abs_p95"])),
            "detector_dropout": min(0.25, max(0.02, 1.0 - metrics["detector_percent"]["median"] / 100.0)),
            "corner_jitter_px": 2.0,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps(profile, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
