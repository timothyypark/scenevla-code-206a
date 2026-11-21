"""Real flight recording survives lossless video conversion and corruption checks."""

import json
import shutil
from pathlib import Path

import pytest

from drone_vla.flight_media import pack_episode, recorded_images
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
    report = pack_episode(episode)
    assert report["exact_decoded_pixels_verified"]
    assert report["archive_bytes"] < report["original_png_bytes"]
    assert not (episode / "physx/images").exists()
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
