"""Checkpointed CPU qualification, PhysX recording, attention audit and draft labels."""

import argparse
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from drone_vla.episode_catalog import read_json, read_lines, write_catalog
from drone_vla.flight_audit import inspect_batch
from drone_vla.flight_media import make_review, pack_episode
from drone_vla.language_drafts import draft_batch
from drone_vla.missions import ROOT
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import dump_json


def run(command: list[str], log: Path, gpu: str = "") -> None:
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": gpu,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PXR_WORK_THREAD_LIMIT": "1",
    }
    with log.open("w") as stream:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    assert result.returncode == 0, (
        f"Failed ({result.returncode}): {' '.join(command)}; see {log}"
    )


def record_batch(batch: Path, volume: Path, gpu: str) -> None:
    assert shutil.disk_usage(batch).free > 20 * 1024**3, (
        "Less than 20 GiB free; collection stopped before filling disk"
    )
    info = read_json(batch / "batch_manifest.json")
    assert not info["failures"] and len(info["episodes"]) == info["requested"]
    if not (batch / "physics_collection_complete.json").exists():
        run(
            ["scripts/run_vla_flight.sh", "--batch", str(batch), "--lossless"],
            batch / "physx.log",
            gpu,
        )
    for entry in info["episodes"]:
        folder = batch / entry["folder"]
        if not (folder / "physx/media.json").exists():
            pack_episode(folder)
    if not (batch / "visibility_complete.json").exists():
        run(
            [
                "scripts/run_vla_visibility.sh",
                "audit",
                "--batch",
                str(batch),
                "--volume",
                str(volume),
            ],
            batch / "visibility.log",
            gpu,
        )
    assert read_json(batch / "visibility_complete.json")["passed"]


def finish_batch(batch: Path, volume: Path) -> dict[str, Any]:
    """Audit closed recordings and publish a receipt only after every check passes."""
    info = read_json(batch / "batch_manifest.json")
    for entry in info["episodes"]:
        make_review(batch / entry["folder"])
    report = inspect_batch(batch, volume)
    assert report["qualified"] == report["requested"]
    if not (batch / "language/summary.json").exists():
        draft_batch(batch)
    from drone_vla.mission_preview import preview

    preview(batch)
    dump_json(
        batch / "collection_complete.json",
        {
            "qualified": report["qualified"],
            "batch_sha256": digest(batch / "batch_manifest.json"),
            "qualification_sha256": digest(batch / "qualification.json"),
            "language_sha256": digest(batch / "language/episodes.jsonl"),
            "label_status": "preliminary_unreviewed",
            "controller": info["controller"],
        },
    )
    return report


def collect_batch(batch: Path, volume: Path, gpu: str) -> dict[str, Any]:
    record_batch(batch, volume, gpu)
    return finish_batch(batch, volume)


def campaign_plan(
    root: Path, suite: Path, count: int, batch_size: int, seed: int
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    assert count > 0 and batch_size > 0 and count % batch_size == 0
    plan = {
        "suite": str(suite.resolve()),
        "suite_sha256": digest(suite),
        "requested": count,
        "batch_size": batch_size,
        "seed": seed,
    }
    path = root / "campaign.json"
    if path.exists():
        assert read_json(path) == plan, (
            "Campaign configuration changed; use a new output directory"
        )
    else:
        dump_json(path, plan)
    return plan


def generate_campaign(
    root: Path, suite: Path, count: int, batch_size: int, seed: int, workers: int
) -> None:
    plan = campaign_plan(root, suite, count, batch_size, seed)
    assert 1 <= workers <= 8

    def generate_one(index: int) -> str:
        batch = root / f"batch_{index:03d}"
        marker = batch / "cpu_complete.json"
        if marker.exists():
            assert read_json(marker)["batch_sha256"] == digest(
                batch / "batch_manifest.json"
            )
            return batch.name
        run(
            [
                "scripts/run_vla_cpu.sh",
                "-m",
                "drone_vla.flight_collection",
                "generate",
                "--suite",
                str(suite),
                "--output",
                str(batch),
                "--count",
                str(batch_size),
                "--seed",
                str(seed + index),
                "--attempts",
                "3",
            ],
            root / f"{batch.name}_cpu.log",
        )
        info = read_json(batch / "batch_manifest.json")
        assert not info["failures"] and len(info["episodes"]) == batch_size
        dump_json(
            marker,
            {
                "batch_sha256": digest(batch / "batch_manifest.json"),
                "accepted": batch_size,
            },
        )
        return batch.name

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(generate_one, i) for i in range(count // batch_size)]
        for future in as_completed(futures):
            try:
                print("CPU_BATCH_COMPLETE", future.result(), flush=True)
            except (AssertionError, OSError) as exc:
                dump_json(root / "cpu_failure.json", {"error": str(exc)})
                for pending in futures:
                    pending.cancel()
                raise
    signatures = [
        e["reference_signature"]
        for p in sorted(root.glob("batch_*/batch_manifest.json"))
        for e in read_json(p)["episodes"]
    ]
    assert len(signatures) == len(set(signatures)) == count
    dump_json(
        root / "cpu_complete.json", {**plan, "unique_qualified_references": count}
    )


def collect_campaign(root: Path, volume: Path, gpu: str) -> None:
    plan = read_json(root / "campaign.json")
    assert digest(Path(plan["suite"])) == plan["suite_sha256"]
    for index in range(plan["requested"] // plan["batch_size"]):
        batch = root / f"batch_{index:03d}"
        while not (batch / "cpu_complete.json").exists():
            assert not (root / "cpu_failure.json").exists(), (
                "CPU campaign failed; inspect its logs"
            )
            time.sleep(5)
        marker = batch / "collection_complete.json"
        if marker.exists():
            complete = read_json(marker)
            assert complete["qualification_sha256"] == digest(
                batch / "qualification.json"
            )
            assert complete["language_sha256"] == digest(
                batch / "language/episodes.jsonl"
            )
        else:
            collect_batch(batch, volume, gpu)
        print("QUALIFIED_BATCH_COMPLETE", batch.name, flush=True)
    records = [
        r
        for p in sorted(root.glob("batch_*/language/episodes.jsonl"))
        for r in read_lines(p)
    ]
    assert len(records) == plan["requested"] and all(
        r["qualification"] == "simulation_qualified" for r in records
    )
    signatures = [r["reference_sha256"] for r in records]
    assert len(set(signatures)) == len(signatures)
    output = root / "language"
    output.mkdir(exist_ok=True)
    summary = write_catalog(output, records)
    dump_json(
        root / "collection_complete.json",
        {
            **summary,
            "controller": "pinned_geometric_with_simulated_rate_servo",
            "scope": "All episodes passed CPU stress, actual PhysX execution, saved-recording integrity and rendered attention. Language remains preliminary.",
        },
    )


def campaign_status(root: Path) -> dict[str, Any]:
    plan = read_json(root / "campaign.json")
    return {
        "requested": plan["requested"],
        "cpu_qualified": sum(
            len(read_json(p)["episodes"])
            for p in root.glob("batch_*/batch_manifest.json")
        ),
        "physx_passed": sum(
            bool(read_json(p)["physics_passed"])
            for p in root.glob("batch_*/episode_*/physx/flight_complete.json")
        ),
        "rendered_attention_passed": sum(
            bool(read_json(p)["passed"])
            for p in root.glob("batch_*/episode_*/visibility/validation.json")
        ),
        "fully_qualified_with_draft_labels": sum(
            read_json(p)["qualified"]
            for p in root.glob("batch_*/collection_complete.json")
        ),
        "complete": (root / "collection_complete.json").exists(),
        "visual_descriptions_completed": sum(
            read_json(p)["episodes"]
            for p in root.glob("batch_*/video_language/complete.json")
        ),
        "video_label_stage_complete": (root / "video_labels_complete.json").exists(),
        "collection_failure": read_json(root / "collection_failure.json")
        if (root / "collection_failure.json").exists()
        else {},
        "video_caption_failure": read_json(root / "video_caption_failure.json")
        if (root / "video_caption_failure.json").exists()
        else {},
        "cpu_failure": read_json(root / "cpu_failure.json")
        if (root / "cpu_failure.json").exists()
        else {},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["generate", "collect", "batch", "status"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--suite", type=Path, default=ROOT / "configs/vla/missions/collection_1000.yaml"
    )
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--gpu", default="0")
    parser.add_argument(
        "--volume",
        type=Path,
        default=ROOT / "outputs/synthetic/semantic_visibility_20261115.usdz",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "generate":
        try:
            generate_campaign(
                root,
                args.suite.resolve(),
                args.count,
                args.batch_size,
                args.seed,
                args.workers,
            )
        except (AssertionError, OSError) as exc:
            dump_json(root / "cpu_failure.json", {"error": str(exc)})
            raise
    elif args.command == "collect":
        try:
            collect_campaign(root, args.volume.resolve(), args.gpu)
        except (AssertionError, OSError) as exc:
            dump_json(root / "collection_failure.json", {"error": str(exc)})
            raise
    elif args.command == "status":
        print(campaign_status(root))
    else:
        collect_batch(root, args.volume.resolve(), args.gpu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
