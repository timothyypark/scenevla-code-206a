"""Export compact evidence only after every requested flight and visual draft finishes."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from drone_vla.episode_catalog import read_json, read_lines
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import dump_json


def export_completed_campaign(root: Path, output: Path) -> dict[str, Any]:
    plan = read_json(root / "campaign.json")
    count = plan["requested"]
    assert read_json(root / "cpu_complete.json")["unique_qualified_references"] == count
    assert read_json(root / "collection_complete.json")["episodes"] == count
    video_complete = read_json(root / "video_labels_complete.json")
    records_path = root / "video_language/episodes.jsonl"
    assert video_complete["episodes"] == count
    assert video_complete["records_sha256"] == digest(records_path)
    records = read_lines(records_path)
    by_folder = {Path(r["source_episode"]).resolve(): r for r in records}
    assert len(records) == len(by_folder) == count
    assert len({r["episode_id"] for r in records}) == count
    signatures, reports, batch_evidence, missions = [], [], [], []
    for index in range(count // plan["batch_size"]):
        batch = root / f"batch_{index:03d}"
        complete = read_json(batch / "collection_complete.json")
        for key, name in (
            ("batch_sha256", "batch_manifest.json"),
            ("qualification_sha256", "qualification.json"),
            ("language_sha256", "language/episodes.jsonl"),
        ):
            assert complete[key] == digest(batch / name)
        manifest = read_json(batch / "batch_manifest.json")
        qualified = read_json(batch / "qualification.json")
        assert qualified["qualified"] == qualified["requested"] == plan["batch_size"]
        assert not qualified["generation_failures"]
        assert qualified["batch_manifest_sha256"] == complete["batch_sha256"]
        assert manifest["suite_sha256"] == plan["suite_sha256"]
        batch_captions = batch / "video_language/episodes.jsonl"
        assert read_json(batch / "video_language/complete.json")[
            "records_sha256"
        ] == digest(batch_captions)
        for row in read_lines(batch_captions):
            assert row == by_folder[Path(row["source_episode"]).resolve()]
        for entry, report in zip(
            manifest["episodes"], qualified["episodes"], strict=True
        ):
            folder = (batch / entry["folder"]).resolve()
            record = by_folder[folder]
            assert report["folder"] == entry["folder"] and report["qualified"]
            assert record["qualification"] == "simulation_qualified"
            assert record["reference_sha256"] == entry["reference_sha256"]
            for evidence in record["evidence"].values():
                assert digest(Path(evidence["path"])) == evidence["sha256"]
            caption = record["visual_caption"]
            assert caption["reference_sha256"] == record["reference_sha256"]
            assert caption["camera_frames_sha256"] == digest(
                folder / "physx/frames.jsonl"
            )
            assert caption["lossless_rgb_sha256"] == digest(folder / "physx/rgb.mkv")
            assert caption["visibility_frames_sha256"] == digest(
                folder / "visibility/frames.jsonl"
            )
            assert all(
                set(frame["confirmed_visible_objects"])
                == set(frame["model_visible_objects"])
                & set(frame["rendered_visible_objects"])
                for frame in caption["frame_observations"]
            )
            assert caption["description"].strip()
            signatures.append(entry["reference_signature"])
            missions.append(entry["mission"])
            reports.append(report)
        batch_evidence.append(
            {
                "batch": batch.name,
                "qualification_sha256": complete["qualification_sha256"],
                "batch_sha256": complete["batch_sha256"],
                "video_labels_sha256": digest(batch_captions),
                "controller": manifest["controller"],
                "controller_sha256": manifest["controller_sha256"],
            }
        )
    assert len(signatures) == len(set(signatures)) == count
    summary = {
        "schema": "completed_controller_camera_campaign_v1",
        "episodes": count,
        "unique_references": count,
        "cpu_stress_trials": sum(r["cpu_trials"] for r in reports),
        "physx_flights": count,
        "rendered_attention_passed": count,
        "preliminary_visual_descriptions": count,
        "sampled_rgb_frames": sum(
            len(r["visual_caption"]["frame_observations"]) for r in records
        ),
        "rgb_frames_needing_manual_review": sum(
            r["visual_caption"]["frames_needing_review"] for r in records
        ),
        "simulation_hours": sum(r["duration_s"] for r in records) / 3600,
        "task_counts": dict(Counter(missions)),
        "worst_cpu_metrics": {
            key: max(r["worst_cpu_metrics"][key] for r in reports)
            for key in reports[0]["worst_cpu_metrics"]
        },
        "worst_physx_metrics": {
            key: max(r["execution_metrics"][key] for r in records)
            for key in records[0]["execution_metrics"]
        },
        "minimum_cpu_clearance_m": min(r["minimum_cpu_clearance_m"] for r in reports),
        "records_sha256": digest(records_path),
        "campaign": plan,
        "batches": batch_evidence,
        "scope": "Every recording passed configured simulation checks. Language actions come from verified execution; RGB object observations are sampled-frame drafts with disagreements flagged for review. No physical-flight certification or full-video review claim.",
        "local_review_page": str(root / "video_language/index.html"),
    }
    # All checks precede export. The raw evidence and editable labels stay local.
    output.mkdir(parents=True, exist_ok=True)
    (output / "episodes.jsonl").write_bytes(records_path.read_bytes())
    dump_json(output / "summary.json", summary)
    (output / "README.md").write_text(
        f"# Completed controller-qualified collection\n\n"
        f"{count} distinct flights passed all configured CPU stress trials, PhysX, "
        "recording integrity and rendered camera-attention checks. Each has a "
        "preliminary execution labels and object observations from sampled recorded RGB.\n\n"
        "`summary.json` contains counts, worst measured metrics and audit hashes; "
        "`episodes.jsonl` pairs every flight with its task events, language drafts "
        "and evidence provenance. RGB/state payloads and the review page remain "
        f"local under `{root}`.\n\n{summary['scope']}\n"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export_completed_campaign(args.root.resolve(), args.output.resolve())
    print(
        json.dumps(
            {k: result[k] for k in ("episodes", "cpu_stress_trials", "records_sha256")}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
