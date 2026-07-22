# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Evaluation metrics, episode scoring, video paths, and deployment-test events.

* **ACN-style scoring**: aggregate mean reward, length, success/crash rates from
  per-episode dicts (placeholder hooks for domain-specific ACN rubrics).
* **Deployment events**: JSONL on disk under ``<run>/evals/``; optional Hub sync
  via :func:`utils.hf_utils.append_deployment_event_to_hub`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class EpisodeRecord:
    """One finished episode."""

    index: int
    reward_sum: float
    length: int
    terminated: bool
    truncated: bool
    success: bool | None = None
    extras: dict[str, Any] = field(default_factory=dict)


def aggregate_episodes(records: Iterable[EpisodeRecord]) -> dict[str, float]:
    """Scalar summary for W&B / CSV / ACN reports."""
    recs = list(records)
    if not recs:
        return {
            "episodes": 0.0,
            "mean_return": 0.0,
            "mean_length": 0.0,
            "crash_rate": 0.0,
            "success_rate": 0.0,
        }
    n = len(recs)
    mean_ret = sum(r.reward_sum for r in recs) / n
    mean_len = sum(r.length for r in recs) / n
    crashes = sum(1 for r in recs if r.terminated and not r.truncated)
    crash_rate = crashes / n
    successes = [r for r in recs if r.success is not None]
    success_rate = sum(1 for r in successes if r.success) / len(successes) if successes else 0.0
    return {
        "episodes": float(n),
        "mean_return": float(mean_ret),
        "mean_length": float(mean_len),
        "crash_rate": float(crash_rate),
        "success_rate": float(success_rate),
    }


def acn_style_score(summary: dict[str, float], *, w_return: float = 1.0, w_success: float = 1.0) -> float:
    """Simple weighted scalar for ranking (extend with real ACN weights)."""
    return w_return * summary["mean_return"] + w_success * summary["success_rate"]


@dataclass
class DeploymentEventRecorder:
    """Append-only JSONL for crashes, errors, and timeouts (deployment tests)."""

    jsonl_path: Path
    source: str = "unknown"
    _hf_repo: str | None = None
    _push_hf: bool = False

    def __init__(
        self,
        evals_dir: str | os.PathLike[str],
        *,
        source: str = "unknown",
        hf_repo: str | None = None,
        push_hf: bool = False,
    ) -> None:
        p = Path(evals_dir)
        p.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = p / "deployment_events.jsonl"
        self.source = source
        self._hf_repo = hf_repo or os.environ.get("HF_DEPLOYMENT_REPO") or None
        self._push_hf = push_hf and bool(self._hf_repo)

    def record(
        self,
        kind: str,
        message: str,
        *,
        extra: dict[str, Any] | None = None,
        sync_hub: bool | None = None,
    ) -> dict[str, Any]:
        """*kind* examples: ``crash``, ``error``, ``timeout``, ``stack_not_ready``."""
        event = {
            "ts": utc_iso(),
            "source": self.source,
            "kind": kind,
            "message": message,
        }
        if extra:
            event["extra"] = extra
        line = json.dumps(event, separators=(",", ":"), ensure_ascii=False)
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

        do_hub = self._push_hf if sync_hub is None else sync_hub
        if do_hub and self._hf_repo:
            try:
                from drone_racer.utils.hf_utils import append_deployment_event_to_hub

                append_deployment_event_to_hub(event, repo_id=self._hf_repo)
            except Exception:
                pass
        return event


def default_video_dir(run_videos: str | os.PathLike[str], label: str = "eval") -> Path:
    """Return a subdirectory for gym ``RecordVideo`` or manual dumps."""
    p = Path(run_videos) / label
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_eval_summary(evals_dir: str | os.PathLike[str], summary: dict[str, Any]) -> Path:
    """Write ``eval_summary.json`` for a run."""
    p = Path(evals_dir)
    p.mkdir(parents=True, exist_ok=True)
    out = p / "eval_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out
