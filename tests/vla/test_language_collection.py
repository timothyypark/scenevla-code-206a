"""Recorded execution -> evidence catalog -> reviewed language export integration."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from drone_vla.episode_catalog import (
    label_record,
    merge_labels,
    read_json,
    screen_reference,
)
from drone_vla.flight_validation import validate_trace
from drone_vla.missions import ROOT, Mission
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import Trajectory


@pytest.fixture(scope="module")
def recorded_episode() -> tuple:
    batch = ROOT / "outputs/synthetic/dynamic_curriculum_20261115_v5"
    if not batch.exists():
        pytest.skip("Collected PhysX evidence is required for this integration test")
    entry = read_json(batch / "batch_manifest.json")["episodes"][2]
    mission = Mission.read(
        ROOT / "configs/vla/missions/curriculum_faces.yaml", "gate_pass"
    )
    record = label_record(batch / entry["folder"], entry, mission, True)
    return record, mission, batch / entry["folder"]


def test_recorded_events_and_language_round_trip(
    recorded_episode: tuple, tmp_path: Path
) -> None:
    record, _, _ = recorded_episode
    assert record["qualification"] == "simulation_qualified"
    assert record["state_hashes_verified"]
    passages = [e for e in record["observed_events"] if e["type"] == "gate_passage"]
    assert len(passages) == 1 and passages[0]["gate"] == 1
    assert passages[0]["start_s"] < passages[0]["end_s"] < record["duration_s"]
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(json.dumps(record) + "\n")
    language = copy.deepcopy(record["language"])
    language.update(
        instruction="Fly through the lower opening of gate one.",
        outcome_description="Passed gate one and stopped.",
        reviewer="integration_test",
        review_status="reviewed",
        segments=[
            {
                "start_s": passages[0]["start_s"],
                "end_s": passages[0]["end_s"],
                "text": "Pass through gate one.",
            }
        ],
    )
    annotations = {
        "schema": "flight_language_annotations_v1",
        "episodes": [
            {
                "episode_id": record["episode_id"],
                "reference_sha256": record["reference_sha256"],
                "language": language,
            }
        ],
    }
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps(annotations))
    output = tmp_path / "merged.jsonl"
    merge_labels(catalog, labels, output)
    merged = json.loads(output.read_text())
    assert merged["language"] == language
    assert (
        merged["observed_events"] == record["observed_events"]
        and merged["evidence"] == record["evidence"]
    )
    annotations["episodes"][0]["language"]["segments"][0]["end_s"] = (
        record["duration_s"] + 1
    )
    labels.write_text(json.dumps(annotations))
    with pytest.raises(AssertionError):
        merge_labels(catalog, labels, tmp_path / "invalid.jsonl")
    annotations["episodes"][0]["reference_sha256"] = "wrong_reference"
    labels.write_text(json.dumps(annotations))
    with pytest.raises(AssertionError):
        merge_labels(catalog, labels, tmp_path / "wrong_reference.jsonl")


def test_reference_screen_separates_clearance_from_timing(
    recorded_episode: tuple,
) -> None:
    _, mission, folder = recorded_episode
    tr = Trajectory.read(folder / "reference.npz")
    original = screen_reference(mission, tr)
    assert original["status"] == "controller_test_required"
    tr.durations *= 0.1
    fast = screen_reference(mission, tr)
    assert fast["status"] == "retime_required" and not fast["blocked_segments"]
    tr.points[1] = mission.geometry.centers[0]
    blocked = screen_reference(mission, tr)
    assert blocked["status"] == "replan_required" and blocked["blocked_segments"]


def test_acados_execution_and_failure_evidence() -> None:
    batch = ROOT / "outputs/synthetic/acados_retimed_20261120"
    if not (batch / "report.json").exists():
        pytest.skip("Run the pinned acados qualification sweep first")
    report = read_json(batch / "report.json")
    assert report["source_commit"] == "01db15d5b78bff8ffee093cb4a55f9f74ca994b8"
    assert not report["collection_admitted"]
    candidates = [r for r in report["results"] if r["mission"] == "approach_dog"]
    assert any(r["passed"] for r in candidates)
    assert any(r.get("faults") for r in candidates)
    for result in candidates[:3]:
        folder = batch / result["folder"]
        meta = read_json(folder / "mission.json")
        assert digest(folder / "physics.npz") == result["trace_sha256"]
        mission = Mission.read(
            ROOT / "configs/vla/missions/curriculum_faces.yaml", result["mission"]
        )
        with np.load(folder / "physics.npz") as data:
            trace = {k: data[k] for k in data.files}
        checked = validate_trace(mission, meta, trace)
        assert checked["passed"] == result["validation"]["passed"]
        assert np.any(trace["mpcc_active"])
        solver = read_json(folder / "solver.json")
        assert solver and all(r["controller"] == "acados_v7" for r in solver)
        if result["faults"]:
            assert not result["passed"]
