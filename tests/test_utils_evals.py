# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

from __future__ import annotations

from drone_racer.utils.evals import (
    DeploymentEventRecorder,
    EpisodeRecord,
    acn_style_score,
    aggregate_episodes,
    write_eval_summary,
)


def test_aggregate_episodes_empty():
    s = aggregate_episodes([])
    assert s["episodes"] == 0.0


def test_aggregate_episodes_basic():
    recs = [
        EpisodeRecord(0, 10.0, 100, True, False, success=False),
        EpisodeRecord(1, 20.0, 50, False, True, success=True),
    ]
    s = aggregate_episodes(recs)
    assert s["episodes"] == 2.0
    assert s["mean_return"] == 15.0


def test_acn_style_score():
    s = {"mean_return": 1.0, "success_rate": 0.5, "episodes": 1.0, "mean_length": 1.0, "crash_rate": 0.0}
    assert acn_style_score(s) > 0


def test_deployment_event_recorder_jsonl(tmp_path):
    rec = DeploymentEventRecorder(tmp_path, source="test", push_hf=False)
    rec.record("crash", "hit gate", extra={"n": 1})
    text = rec.jsonl_path.read_text(encoding="utf-8")
    assert "crash" in text and "hit gate" in text


def test_write_eval_summary(tmp_path):
    p = write_eval_summary(tmp_path, {"ok": True})
    assert p.is_file()
    assert "ok" in p.read_text(encoding="utf-8")
