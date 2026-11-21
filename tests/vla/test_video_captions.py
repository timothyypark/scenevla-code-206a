"""Real lossless camera frames and local visual-caption provenance stay aligned."""

import json
from pathlib import Path

import pytest

from drone_vla.campaign_report import export_completed_campaign
from drone_vla.missions import ROOT
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import dump_json
from drone_vla.video_captions import INPUT_FORMAT, MODEL_REVISION, selected_frames


def test_sampled_video_frames_include_actual_gate_crossings() -> None:
    episode = ROOT / "outputs/synthetic/collection_pilot_20261120/episode_000001"
    if not (episode / "physx/media.json").exists():
        pytest.skip("Requires the lossless three-task pilot")
    images, frames = selected_frames(episode)
    assert len(images) == len(frames) >= 20
    assert all(image.width <= 384 and image.height <= 216 for image in images)
    times = [frame["t_sim"] for frame in frames]
    assert times == sorted(set(times))
    events = json.loads((episode / "physx/validation.json").read_text())["events"]
    assert events and all(
        min(abs(t - e["t_sim"]) for t in times) <= 1 / 15 for e in events
    )
    phases = json.loads((episode / "mission.json").read_text())["phases"]
    assert all(
        min(abs(t - (p["start_s"] + p["end_s"]) / 2) for t in times) <= 1 / 15
        for p in phases
    )


def test_actual_visual_descriptions_preserve_controller_qualification() -> None:
    batch = ROOT / "outputs/synthetic/collection_pilot_20261120"
    path = batch / "video_language/episodes.jsonl"
    if not path.exists():
        pytest.skip("Run the local vision-language pilot first")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 3
    for record in records:
        assert record["qualification"] == "simulation_qualified"
        assert record["language"]["review_status"] == "unreviewed"
        caption = record["visual_caption"]
        assert caption["model"]["revision"] == MODEL_REVISION
        assert caption["input_format"] == INPUT_FORMAT
        assert caption["description"].strip() and len(caption["sampled_frames"]) >= 20
        assert caption["reference_sha256"] == record["reference_sha256"]
        assert not caption["full_video_reviewed"]
        folder = Path(record["source_episode"]) / "physx"
        assert caption["camera_frames_sha256"] == digest(folder / "frames.jsonl")
        assert caption["lossless_rgb_sha256"] == digest(folder / "rgb.mkv")
        assert caption["visibility_frames_sha256"] == digest(
            folder.parent / "visibility/frames.jsonl"
        )
        for frame in caption["frame_observations"]:
            assert set(frame["confirmed_visible_objects"]) == set(
                frame["model_visible_objects"]
            ) & set(frame["rendered_visible_objects"])
        if folder.parent.name == "episode_000000":
            assert (
                "DINOSAUR"
                in caption["frame_observations"][-1]["confirmed_visible_objects"]
            )
        if folder.parent.name == "episode_000001":
            assert (
                "DOG" in caption["frame_observations"][-1]["confirmed_visible_objects"]
            )


def test_completed_campaign_export_requires_all_real_evidence(tmp_path: Path) -> None:
    pilot = ROOT / "outputs/synthetic/collection_pilot_20261120"
    if not (pilot / "video_language/complete.json").exists():
        pytest.skip("Run the local vision-language pilot first")
    root = tmp_path / "campaign"
    root.mkdir()
    (root / "batch_000").symlink_to(pilot, target_is_directory=True)
    (root / "video_language").symlink_to(
        pilot / "video_language", target_is_directory=True
    )
    manifest = json.loads((pilot / "batch_manifest.json").read_text())
    dump_json(
        root / "campaign.json",
        {
            "requested": 3,
            "batch_size": 3,
            "suite_sha256": manifest["suite_sha256"],
        },
    )
    dump_json(root / "cpu_complete.json", {"unique_qualified_references": 3})
    dump_json(root / "collection_complete.json", {"episodes": 3})
    output = tmp_path / "evidence"
    with pytest.raises(FileNotFoundError):
        export_completed_campaign(root, output)
    assert not output.exists()
    dump_json(
        root / "video_labels_complete.json",
        {
            "episodes": 3,
            "records_sha256": digest(pilot / "video_language/episodes.jsonl"),
        },
    )
    summary = export_completed_campaign(root, output)
    assert summary["episodes"] == summary["physx_flights"] == 3
    assert summary["cpu_stress_trials"] == 9
    assert len(summary["task_counts"]) == 3
    assert digest(output / "episodes.jsonl") == digest(
        pilot / "video_language/episodes.jsonl"
    )
    dump_json(root / "collection_complete.json", {"episodes": 2})
    with pytest.raises(AssertionError):
        export_completed_campaign(root, tmp_path / "incomplete")
