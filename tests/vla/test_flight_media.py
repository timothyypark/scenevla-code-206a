"""Real flight recording survives lossless video conversion and corruption checks."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from drone_vla.flight_media import (
    ArchiveRecording,
    make_review,
    pack_episode,
    recorded_images,
)
from drone_vla.flight_render import inspect_physics_episode
from drone_vla.language_drafts import draft_episode
from drone_vla.missions import ROOT, Mission


def test_lossless_recording_and_independent_audit(tmp_path: Path) -> None:
    source = ROOT / "outputs/synthetic/dynamic_curriculum_20261115_v5/episode_000000"
    if not source.exists():
        pytest.skip("Requires the retained geometric-controller pilot recording")
    episode = tmp_path / "episode"
    episode.mkdir()
    for name in ("reference.npz", "mission.json"):
        shutil.copy2(source / name, episode / name)
    shutil.copytree(source / "physx", episode / "physx")
    receipts = {
        name: (episode / "physx" / name).read_bytes()
        for name in ("integrity.json", "flight_complete.json")
    }
    report = pack_episode(episode)
    assert report["exact_decoded_pixels_verified"]
    assert report["archive_bytes"] < report["original_png_bytes"]
    assert len(list((episode / "physx/images").glob("*.png"))) == len(report["frames"])
    for name, original in receipts.items():
        assert (episode / "physx" / name).read_bytes() == original
    assert (episode / "review.mp4").exists()
    audit = inspect_physics_episode(episode)
    assert audit["recording_valid"] and audit["physics_passed"]
    rows = [
        json.loads(line)
        for line in (episode / "physx/frames.jsonl").read_text().splitlines()
    ]
    assert len(list(recorded_images(episode / "physx", rows))) == audit["frames"]
    with (episode / "physx/rgb.mkv").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(AssertionError):
        inspect_physics_episode(episode)


def test_native_rgb_capture_round_trip(tmp_path: Path) -> None:
    source = (
        ROOT / "outputs/synthetic/dynamic_curriculum_20261115_v5/episode_000000/physx"
    )
    if not source.exists():
        pytest.skip("Requires the retained geometric-controller pilot recording")
    destination = tmp_path / "physx"
    destination.mkdir()
    recorder = ArchiveRecording(
        destination, json.loads((source / "manifest.json").read_text())
    )
    rows = [
        json.loads(line)
        for line in (source / "frames.jsonl").read_text().splitlines()[:6]
    ]
    originals = []
    for row in rows:
        bgr = cv2.imread(str(source / row["image"]))
        assert bgr is not None
        originals.append(bgr)
        recorder.enqueue(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), row)
    assert recorder.close("finished")["frames"] == len(rows)
    decoded_rows = [
        json.loads(line)
        for line in (destination / "frames.jsonl").read_text().splitlines()
    ]
    for expected, actual in zip(
        originals, recorded_images(destination, decoded_rows), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    assert not list(destination.rglob("*.png"))
    make_review(tmp_path)
    assert (tmp_path / "review.mp4").stat().st_size > 0


def test_ordered_passages_produce_preliminary_video_review_labels(
    tmp_path: Path,
) -> None:
    batch = ROOT / "outputs/synthetic/dynamic_curriculum_20261115_v5"
    if not batch.exists():
        pytest.skip("Requires the retained geometric-controller pilot recording")
    manifest = json.loads((batch / "batch_manifest.json").read_text())
    entry = next(e for e in manifest["episodes"] if e["mission"] == "gate_sequence")
    source = batch / entry["folder"]
    episode = tmp_path / "episode"
    episode.mkdir()
    for path in source.iterdir():
        (episode / path.name).symlink_to(
            path.resolve(), target_is_directory=path.is_dir()
        )
    mission = Mission.read(Path(manifest["suite"]), entry["mission"])
    record = draft_episode(episode, entry, mission)
    assert record["qualification"] == "simulation_qualified"
    instruction = record["language"]["instruction"]
    assert instruction.index("gate 1") < instruction.index("gate 2")
    assert len(record["language"]["segments"]) == 2
    assert record["language"]["review_status"] == "unreviewed"
    assert not record["label_provenance"]["full_video_reviewed"]
    assert record["label_provenance"]["sampled_rgb_review"] == "pending"
    assert (episode / "language_contact_sheet.jpg").stat().st_size > 1000
