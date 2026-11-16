"""Recompute flight and rendered-attention acceptance from saved evidence."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from drone_vla.flight_render import inspect_physics_episode
from drone_vla.flight_validation import validate_trace
from drone_vla.missions import Mission
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import Trajectory, dump_json


def inspect_visibility(folder: Path, mission: Mission, volume: Path) -> dict[str, Any]:
    destination = folder / "visibility"
    saved = json.loads((destination / "validation.json").read_text())
    assert saved["physics_sha256"] == digest(folder / "physx/physics.npz")
    assert saved["frames_sha256"] == digest(folder / "physx/frames.jsonl")
    assert saved["volume_sha256"] == digest(volume)
    volume_info = json.loads(volume.with_suffix(".json").read_text())
    assert volume_info["sha256"] == digest(volume)
    assert volume_info["source_composite_sha256"] == digest(mission.scene.composite)
    rows = [
        json.loads(line)
        for line in (destination / "frames.jsonl").read_text().splitlines()
    ]
    frames = [
        json.loads(line)
        for line in (folder / "physx/frames.jsonl").read_text().splitlines()
    ]
    assert len(rows) == len(frames) == saved["frames"]
    with np.load(folder / "physx/physics.npz", allow_pickle=False) as data:
        phases = data["step_index"].astype(int)
    for row, frame in zip(rows, frames, strict=True):
        assert row["frame_id"] == frame["frame_id"] and row["tick"] == frame["tick"]
        assert row["phase"] == phases[frame["tick"]]
        pixels = np.asarray(Image.open(destination / f"{row['frame_id']:08d}.png"))
        assert list(pixels.shape[::-1]) == mission.data["camera"]["resolution"]
        assert np.array_equal(np.bincount(pixels.ravel(), minlength=5), row["pixels"])
    assert mission.scene.gates is not None
    labels = {"christmas_dog": 1, "christmas_dino": 2}
    for i, gate in enumerate(g for g in mission.scene.gates.gates if g.enabled):
        for opening in ("lower", "upper"):
            labels[f"gate_{gate.number}_{opening}"] = i + 3
    failures = []
    meta = json.loads((folder / "mission.json").read_text())
    threshold = max(64, round(np.prod(mission.data["camera"]["resolution"]) * 0.002))
    attention = mission.data["attention"]
    for index, phase in enumerate(meta["phases"]):
        mode = phase["attention"]
        if mode not in ("visible", "absent"):
            continue
        selected = [r for r in rows if r["phase"] == index]
        counts = np.array(
            [r["pixels"][labels[phase["target"]["name"]]] for r in selected]
        )
        good = counts >= threshold if mode == "visible" else counts < 16
        longest = current = 0
        for hit in good:
            current = current + 1 if hit else 0
            longest = max(longest, current)
        passed = bool(
            len(good)
            and good.mean() >= attention["minimum_visible_fraction"]
            and longest / mission.data["rates"]["capture_hz"]
            >= attention["minimum_dwell_s"]
        )
        distractor = phase["requirements"].get("distractor")
        if distractor and mode == "visible":
            passed &= bool(
                len(selected)
                and np.mean(
                    [r["pixels"][labels[distractor]] >= threshold for r in selected]
                )
                >= attention["minimum_visible_fraction"]
            )
        if not passed:
            failures.append(phase["id"])
    assert saved["passed"] == (not failures) and saved["failures"] == failures
    return {"passed": not failures, "failures": failures, "frames": len(rows)}


def inspect_batch(batch: Path, volume: Path) -> dict[str, Any]:
    manifest = json.loads((batch / "batch_manifest.json").read_text())
    assert digest(Path(manifest["suite"])) == manifest["suite_sha256"]
    results: list[dict[str, Any]] = []
    for entry in manifest["episodes"]:
        folder = batch / entry["folder"]
        mission = Mission.read(Path(manifest["suite"]), entry["mission"])
        meta = json.loads((folder / "mission.json").read_text())
        assert meta["mission"] == mission.data
        assert digest(folder / "reference.npz") == entry["reference_sha256"]
        assert (folder / "physx/flight_complete.json").exists(), "Incomplete recording"
        trajectory = Trajectory.read(folder / "reference.npz")
        cpu_path = folder / "cpu_recheck.json"
        if not cpu_path.exists():
            cpu_path = folder / "cpu_validation.json"
        cpu = json.loads(cpu_path.read_text())
        assert [r["trial"] for r in cpu] == mission.data["trials"]
        trial_reports = []
        for result in cpu:
            path = folder / result["trace"]
            assert digest(path) == result["trace_sha256"]
            with np.load(path, allow_pickle=False) as archive:
                trace = {key: archive[key] for key in archive.files}
            reference = trajectory.sample(trace["t_sim"])
            np.testing.assert_allclose(
                trace["reference_position"], reference["position"], atol=1e-10, rtol=0
            )
            np.testing.assert_array_equal(trace["step_index"], reference["step_index"])
            checked = validate_trace(mission, meta, trace)
            assert checked["passed"] == result["passed"]
            trial_reports.append(checked)
        physics = inspect_physics_episode(folder)
        visibility = inspect_visibility(folder, mission, volume)
        qualified = (
            all(r["passed"] for r in trial_reports)
            and physics["physics_passed"]
            and visibility["passed"]
        )
        results.append(
            {
                "folder": entry["folder"],
                "mission": entry["mission"],
                "qualified": qualified,
                "cpu_trials": len(trial_reports),
                "physics": physics,
                "rendered_attention": visibility,
                "worst_cpu_metrics": {
                    key: max(r["metrics"][key] for r in trial_reports)
                    for key in trial_reports[0]["metrics"]
                },
                "minimum_cpu_clearance_m": min(
                    r["minimum_clearance_lower_bound_m"] for r in trial_reports
                ),
            }
        )
        print("INDEPENDENT_AUDIT", entry["folder"], qualified, flush=True)
    report = {
        "schema": "flight_mission_qualification_v1",
        "episodes": results,
        "requested": manifest["requested"],
        "qualified": sum(r["qualified"] for r in results),
        "generation_failures": manifest["failures"],
        "controller": manifest["controller"],
        "batch_manifest_sha256": digest(batch / "batch_manifest.json"),
        "visibility_volume_sha256": digest(volume),
        "scope": "Simulation envelope and configured stress cases; geometric controller baseline; no physical flight or learned perception claim",
    }
    dump_json(batch / "qualification.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--volume", type=Path, required=True)
    args = parser.parse_args()
    result = inspect_batch(args.batch, args.volume)
    return int(result["qualified"] != result["requested"])


if __name__ == "__main__":
    raise SystemExit(main())
