"""Inventory recorded behavior, screen references, and prepare manual language labels."""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from drone_vla.missions import ROOT, Mission
from drone_vla.synthetic_recording import digest, states
from drone_vla.trajectory import Trajectory, dump_json


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def screen_reference(mission: Mission, trajectory: Trajectory) -> dict[str, Any]:
    """Exact straight-segment swept checks and analytic quintic derivative maxima.

    This is a necessary reference screen, never a closed-loop certificate.
    Camera pitch is deliberately not interpreted as physical drone attitude.
    """
    distance = np.linalg.norm(np.diff(trajectory.points, axis=0), axis=1)
    duration = trajectory.durations
    yaw = np.abs(np.diff(trajectory.angles[:, 0]))
    metrics = {
        "speed_m_s": float(np.max(1.875 * distance / duration)),
        "acceleration_m_s2": float(np.max(10 / math.sqrt(3) * distance / duration**2)),
        "jerk_m_s3": float(np.max(60 * distance / duration**3)),
        "yaw_rate_deg_s": float(np.rad2deg(np.max(1.875 * yaw / duration))),
    }
    limits = mission.data["limits"]
    bounds = {
        **{key: limits[key] for key in metrics if key in limits},
        "yaw_rate_deg_s": limits["body_rate_deg_s"],
    }
    blocked = [
        i
        for i in range(len(duration))
        if not mission.geometry.clear(
            trajectory.points[i], trajectory.points[i + 1], mission.planning_radius
        )
    ]
    retime = max(
        1.0,
        metrics["speed_m_s"] / mission.data["reference"]["speed_m_s"],
        math.sqrt(
            metrics["acceleration_m_s2"]
            / mission.data["reference"]["acceleration_m_s2"]
        ),
        (metrics["jerk_m_s3"] / mission.data["reference"]["jerk_m_s3"]) ** (1 / 3),
        metrics["yaw_rate_deg_s"] / mission.data["reference"]["yaw_rate_deg_s"],
    )
    return {
        "scope": "Reference geometry and motion only; controller and camera attachment unverified",
        "planning_radius_m": mission.planning_radius,
        "blocked_segments": blocked,
        "metrics": metrics,
        "headroom_fraction": {
            key: 1 - value / bounds[key] for key, value in metrics.items()
        },
        "minimum_uniform_retime_factor": retime,
        "status": "replan_required"
        if blocked
        else "retime_required"
        if retime > 1 + 1e-6
        else "controller_test_required",
        "camera_pitch_range_deg": np.rad2deg(
            [trajectory.angles[:, 1].min(), trajectory.angles[:, 1].max()]
        ).tolist(),
    }


def passage_text(event: dict[str, Any]) -> str:
    return (
        f"Passed gate {event['gate']}, {event['opening']} opening, {event['direction']}"
    )


def label_record(
    folder: Path, entry: dict[str, Any], mission: Mission, physical: bool
) -> dict[str, Any]:
    source = folder / "physx" if physical else folder
    trajectory_path = folder / ("reference.npz" if physical else "trajectory.npz")
    tr = Trajectory.read(trajectory_path)
    manifest = read_json(source / "manifest.json")
    validation = read_json(source / "validation.json")
    recorded = states(source)
    reference = tr.sample(recorded["t_sim"])
    if not physical:
        for field in (
            "position",
            "orientation_wxyz",
            "velocity_world",
            "angular_velocity_rig",
        ):
            np.testing.assert_allclose(
                recorded[field], reference[field], atol=1e-8, rtol=0
            )
    events = (
        validation["events"]
        if physical
        else [e for e in read_lines(source / "events.jsonl") if e["event"] == "passage"]
    )
    phases: list[dict[str, Any]] = []
    if physical:
        meta = read_json(folder / "mission.json")
        for phase, result in zip(meta["phases"], validation["phases"], strict=True):
            phases.append(
                {
                    "id": phase["id"],
                    "kind": phase["kind"],
                    "start_s": phase["start_s"],
                    "end_s": phase["end_s"],
                    "target": phase["target"].get("name", ""),
                    "requirements": phase["requirements"],
                    "attention_requirement": phase["attention"],
                    "execution_checks_passed": not result["failures"],
                    "failures": result["failures"],
                }
            )
        intended = meta["mission"]["steps"]
        video = folder / "review.mp4"
        if not video.exists():
            video = folder.parent / "review_videos" / f"{entry['mission']}.mp4"
        kind = "physx_motor_driven"
        status = "physics_passed" if validation["passed"] else "physics_failed"
        visibility = folder / "visibility/validation.json"
        cpu_path = folder / "cpu_recheck.json"
        if not cpu_path.exists():
            cpu_path = folder / "cpu_validation.json"
        cpu = read_json(cpu_path)
        stress_passed = [trial["trial"] for trial in cpu] == meta["mission"][
            "trials"
        ] and all(trial["passed"] for trial in cpu)
        if visibility.exists():
            status = (
                "simulation_qualified"
                if validation["passed"]
                and read_json(visibility)["passed"]
                and stress_passed
                else "rejected"
            )
        motion = validation["metrics"]
    else:
        intended = manifest["task"]["steps"]
        video = folder.parent / "videos" / f"{folder.name}.mp4"
        kind, status = "kinematic_camera", "kinematic_only"
        motion = {}
    observed = [
        {
            "type": "gate_passage",
            "start_s": e["t_sim"],
            "end_s": e["exit_t_sim"],
            "gate": e["gate"],
            "opening": e["opening"],
            "direction": e["direction"],
            "description": passage_text(e),
            "evidence": "executed_state",
        }
        for e in events
    ]
    if physical:
        observed += [
            {
                "type": p["kind"],
                "start_s": p["start_s"],
                "end_s": p["end_s"],
                "target": p["target"],
                "checks_passed": p["execution_checks_passed"],
                "description": f"{p['kind'].replace('_', ' ')} {p['target']}".strip(),
                "evidence": "executed_state_and_phase_checks",
            }
            for p in phases
        ]
    observed.sort(key=lambda e: (e["start_s"], e["end_s"]))
    reference_hash = digest(trajectory_path)
    identity = digest(source / "manifest.json")
    files = {
        "manifest": source / "manifest.json",
        "validation": source / "validation.json",
        "trajectory": trajectory_path,
        "frames": source / "frames.jsonl",
        "state_index": source / "state/index.json",
    }
    if physical:
        files["physics"] = source / "physics.npz"
        files["cpu_validation"] = cpu_path
        if visibility.exists():
            files["visibility_validation"] = visibility
    return {
        "schema": "flight_language_record_v1",
        "episode_id": identity,
        "source_episode": str(folder.resolve()),
        "execution_kind": kind,
        "qualification": status,
        "controller": manifest.get("controller", "none_camera_playback"),
        "duration_s": tr.duration,
        "clock": "simulation seconds; segment times index frames.jsonl and state/index.json",
        "state_hashes_verified": True,
        "kinematic_state_matches_reference": not physical,
        "rgb_reaudited_this_export": False,
        "reference_sha256": reference_hash,
        "video": str(video.resolve()) if video.exists() else "",
        "intended_steps": intended,
        "observed_events": observed,
        "phases": phases,
        "factual_summary": "; then ".join(passage_text(e) for e in events)
        if events
        else "See the verified task-phase timeline; no gate passage recorded.",
        "reference_screen": screen_reference(mission, tr),
        "execution_metrics": motion,
        "execution_headroom_fraction": {
            key: 1 - value / mission.data["limits"][key]
            for key, value in motion.items()
            if key in mission.data["limits"]
        },
        "evidence": {
            key: {"path": str(path.resolve()), "sha256": digest(path)}
            for key, path in files.items()
        },
        "language": {
            "instruction": "",
            "outcome_description": "",
            "paraphrases": [],
            "segments": [],
            "reviewer": "",
            "review_status": "unreviewed",
        },
    }


def export(output: Path, dataset: Path, batches: list[Path]) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    mission = Mission.read(
        ROOT / "configs/vla/missions/curriculum_faces.yaml", "gate_pass"
    )
    records = []
    for manifest_path in sorted(dataset.glob("batch_*/batch_manifest.json")):
        info = read_json(manifest_path)
        for entry in info["episodes"]:
            folder = manifest_path.parent / entry["folder"]
            assert digest(folder / "trajectory.npz") == entry["trajectory_sha256"]
            records.append(label_record(folder, entry, mission, False))
        print("CATALOG", manifest_path.parent.name, len(records), flush=True)
    for batch in batches:
        info = read_json(batch / "batch_manifest.json")
        for entry in info["episodes"]:
            records.append(label_record(batch / entry["folder"], entry, mission, True))
    return write_catalog(output, records)


def write_catalog(output: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Serialize previously verified evidence and render the local labeling page."""
    assert len({r["episode_id"] for r in records}) == len(records)
    (output / "episodes.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    ui = []
    for record in records:
        ui.append(
            {
                **record,
                "video": os.path.relpath(record["video"], output)
                if record["video"]
                else "",
            }
        )
    template = (ROOT / "drone_vla/language_review.html").read_text()
    (output / "index.html").write_text(
        template.replace("__EPISODES_JSON__", json.dumps(ui).replace("<", "\\u003c"))
    )
    summary = {
        "episodes": len(records),
        "original_camera_episodes": sum(
            r["execution_kind"] == "kinematic_camera" for r in records
        ),
        "qualification_counts": {
            key: sum(r["qualification"] == key for r in records)
            for key in sorted({r["qualification"] for r in records})
        },
        "screen_counts": {
            key: sum(r["reference_screen"]["status"] == key for r in records)
            for key in sorted({r["reference_screen"]["status"] for r in records})
        },
        "episodes_sha256": digest(output / "episodes.jsonl"),
        "language_labels": "Draft/manual labels remain separate from factual events; review status is explicit per episode",
        "scope": "Reference screen of all listed trajectories; existing execution evidence retained; not new controller certification",
    }
    dump_json(output / "summary.json", summary)
    return summary


def merge_labels(catalog: Path, annotations: Path, output: Path) -> None:
    """Accept only language fields; retain immutable execution facts and evidence."""
    records = read_lines(catalog)
    labels = read_json(annotations)
    assert labels["schema"] == "flight_language_annotations_v1"
    entries = labels["episodes"]
    assert len({e["episode_id"] for e in entries}) == len(entries)
    known = {r["episode_id"]: r for r in records}
    for entry in entries:
        assert set(entry) == {"episode_id", "reference_sha256", "language"}
        record = known[entry["episode_id"]]
        assert entry["reference_sha256"] == record["reference_sha256"]
        language = entry["language"]
        assert set(language) == set(record["language"])
        assert language["review_status"] in ("unreviewed", "reviewed", "excluded")
        if language["review_status"] == "reviewed":
            assert language["reviewer"].strip() and (
                language["instruction"].strip()
                or language["outcome_description"].strip()
            )
        assert all(
            isinstance(language[key], str)
            for key in ("instruction", "outcome_description", "reviewer")
        )
        assert isinstance(language["paraphrases"], list) and all(
            isinstance(s, str) for s in language["paraphrases"]
        )
        for segment in language["segments"]:
            assert set(segment) == {"start_s", "end_s", "text"}
            assert all(
                type(segment[key]) in (int, float) and math.isfinite(segment[key])
                for key in ("start_s", "end_s")
            )
            assert 0 <= segment["start_s"] < segment["end_s"] <= record["duration_s"]
            assert isinstance(segment["text"], str) and segment["text"].strip()
        record["language"] = language
    assert not output.exists()
    output.write_text("".join(json.dumps(r) + "\n" for r in records))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("export")
    build.add_argument(
        "--dataset", type=Path, default=ROOT / "outputs/synthetic/dataset_1000_20261114"
    )
    build.add_argument(
        "--batches",
        type=Path,
        nargs="+",
        default=[
            ROOT / "outputs/synthetic/dynamic_curriculum_20261115_v5",
            ROOT / "outputs/synthetic/dynamic_directional_20261115_v2",
        ],
    )
    build.add_argument("--output", type=Path, required=True)
    merge = sub.add_parser("merge")
    merge.add_argument("--catalog", type=Path, required=True)
    merge.add_argument("--annotations", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "export":
        print(json.dumps(export(args.output, args.dataset, args.batches)))
    else:
        merge_labels(args.catalog, args.annotations, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
