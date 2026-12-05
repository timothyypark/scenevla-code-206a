"""Build an RLDS release from completed controller/PhysX campaign batches."""

import argparse
import json
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np
import tensorflow_datasets as tfds

from drone_vla.flight_media import recorded_images
from drone_vla.synthetic_recording import digest, states
from drone_vla.trajectory import dump_json

DATASET = "drone_waypoint"
VERSION = "1.0.0"
CONTROLLER = "pinned_geometric_with_simulated_rate_servo"


def read(path: Path) -> Any:
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Flight:
    path: Path
    split: str
    label: dict[str, Any]
    source: dict[str, Any]
    frames: int


def qualified_flights(root: Path) -> list[Flight]:
    flights = []
    for marker in sorted(root.glob("batch_*/collection_complete.json")):
        batch = marker.parent
        receipt = read(marker)
        for key, file in [
            ("batch_sha256", "batch_manifest.json"),
            ("qualification_sha256", "qualification.json"),
            ("language_sha256", "language/episodes.jsonl"),
        ]:
            assert digest(batch / file) == receipt[key], batch / file
        report = read(batch / "qualification.json")
        assert report["batch_manifest_sha256"] == receipt["batch_sha256"]
        assert receipt["controller"] == report["controller"] == CONTROLLER
        sources = {
            r["folder"]: r for r in read(batch / "batch_manifest.json")["episodes"]
        }
        lines = (batch / "language/episodes.jsonl").read_text().splitlines()
        labels = {
            Path(row["source_episode"]).name: row for row in map(json.loads, lines)
        }
        assert (
            len(labels)
            == len(sources)
            == len(report["episodes"])
            == receipt["qualified"]
        )
        fold = int(batch.name.removeprefix("batch_")) % 10
        split = {3: "val", 7: "test"}.get(fold, "train")
        for row in report["episodes"]:
            source = sources[row["folder"]]
            label = labels[row["folder"]]
            assert (
                row["qualified"]
                and row["physics"]["physics_passed"]
                and row["physics"]["recording_valid"]
            )
            assert row["rendered_attention"]["passed"] and source["cpu_passed"]
            assert (
                label["qualification"] == "simulation_qualified"
                and label["controller"] == CONTROLLER
            )
            assert (
                source["mission"] == row["mission"]
                and source["reference_sha256"] == label["reference_sha256"]
            )
            assert label["language"]["instruction"].strip()
            flights.append(
                Flight(
                    batch / row["folder"],
                    split,
                    label,
                    source,
                    row["physics"]["frames"],
                )
            )
    assert flights, f"No completed collection batches in {root}"
    assert len({flight.label["episode_id"] for flight in flights}) == len(flights)
    assert len({flight.source["reference_signature"] for flight in flights}) == len(
        flights
    )
    return flights


def measured_actions(
    state: dict[str, np.ndarray], ticks: np.ndarray, horizon: int
) -> np.ndarray:
    """Forward, left, up displacement in current yaw frame, and signed yaw change."""
    times = state["tick"]
    assert np.all(np.diff(times) > 0) and np.all(np.diff(state["t_sim"]) > 0)
    start = np.searchsorted(times, ticks)
    end = np.searchsorted(times, ticks + horizon)
    assert np.array_equal(times[start], ticks) and np.array_equal(
        times[end], ticks + horizon
    )
    quat = state["orientation_wxyz"]
    assert np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-4)
    w, x, y, z = quat.T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    dx, dy, dz = (state["position"][end] - state["position"][start]).T
    c, s = np.cos(yaw[start]), np.sin(yaw[start])
    turn = yaw[end] - yaw[start]
    action = np.column_stack(
        (c * dx + s * dy, -s * dx + c * dy, dz, np.arctan2(np.sin(turn), np.cos(turn)))
    )
    assert np.isfinite(action).all()
    return action.astype(np.float32)


def encode_image(bgr: np.ndarray) -> bytes:
    # OpenCV encodes BGR input to a standard RGB PNG; TFDS decodes to RGB.
    image = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    assert ok
    return png.tobytes()


def encode_flight(flight: Flight) -> tuple[dict, np.ndarray, dict]:
    folder = flight.path / "physx"
    label = flight.label
    for key, path in [
        ("manifest", "manifest.json"),
        ("frames", "frames.jsonl"),
        ("state_index", "state/index.json"),
        ("validation", "validation.json"),
        ("cpu_validation", "../cpu_validation.json"),
        ("visibility_validation", "../visibility/validation.json"),
    ]:
        assert digest(folder / path) == label["evidence"][key]["sha256"], folder / path
    manifest = read(folder / "manifest.json")
    assert (
        manifest["schema"] == "dynamic_flight_episode_v1"
        and manifest["controller"] == CONTROLLER
    )
    assert (
        manifest["world_frame"],
        manifest["body_frame"],
        manifest["quaternion"],
    ) == ("nighttime_net_world", "FLU", "Hamilton wxyz")
    assert manifest["reference_sha256"] == label["reference_sha256"]
    assert digest(folder / "manifest.json") == label["episode_id"]
    complete = read(folder / "flight_complete.json")
    assert complete["physics_passed"] and complete["integrity_sha256"] == digest(
        folder / "integrity.json"
    )
    inventory = read(folder / "integrity.json")
    assert manifest["provenance"] == flight.source["provenance"]
    for file in ("summary.json", "media.json"):
        if file in inventory:
            assert digest(folder / file) == inventory[file]["sha256"], folder / file
    assert inventory["physics.npz"]["sha256"] == label["evidence"]["physics"]["sha256"]
    summary = read(folder / "summary.json")
    assert (
        summary["outcome"] == "finished"
        and not summary["recording_error"]
        and not summary["dropped_frames"]
    )
    assert manifest["mission"]["rates"] == {
        "physics_hz": 480,
        "state_hz": 120,
        "capture_hz": 15,
    }
    rows = [
        json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()
    ]
    assert len(rows) == flight.frames == summary["frames"]
    ticks = np.array([row["tick"] for row in rows])
    assert np.array_equal(ticks, 32 * np.arange(len(rows)))
    assert np.allclose([row["t_sim"] for row in rows], ticks / 480, rtol=0, atol=1e-6)
    state = states(folder)
    assert np.array_equal(state["tick"], 4 * np.arange(summary["samples"]))
    assert np.allclose(state["t_sim"], state["tick"] / 480, rtol=0, atol=1e-5)
    assert ticks[-1] == state["tick"][-1]
    frame_ids = np.flatnonzero((ticks + 240 <= ticks[-1]) & (ticks % 160 == 0))
    actions = measured_actions(state, ticks[frame_ids], 240)
    selected = dict(zip(frame_ids, actions, strict=True))
    assert len(selected) > 0
    steps = []
    for i, (row, bgr) in enumerate(
        zip(rows, recorded_images(folder, rows), strict=True)
    ):
        assert row["frame_id"] == i
        last = i == len(rows) - 1
        if i not in selected and not last:
            continue
        if "media.json" not in inventory:
            assert digest(folder / row["image"]) == inventory[row["image"]]["sha256"]
        steps.append(
            {
                "observation": {"image": encode_image(bgr)},
                "tick": row["tick"],
                "action": np.zeros(4, np.float32) if last else selected[i],
                "language_instruction": label["language"]["instruction"],
                "is_first": i == 0,
                "is_last": last,
                "is_terminal": last,
            }
        )
    info = {
        "id": label["episode_id"],
        "source": f"{flight.path.parent.name}/{flight.path.name}",
        "task": flight.source["mission"],
        "split": flight.split,
        "examples": len(actions),
        "reference_signature": flight.source["reference_signature"],
        "reference_sha256": label["reference_sha256"],
        "integrity_sha256": complete["integrity_sha256"],
        "provenance": manifest["provenance"],
        "recorder_commit": manifest["source"]["commit"],
        "label_review": label["language"]["review_status"],
    }
    return {"episode_id": info["id"], "steps": steps}, actions, info


EncodedFlight = tuple[dict, np.ndarray, dict]


def training_statistics(train_actions: list[np.ndarray]) -> dict:
    values = np.concatenate(train_actions)
    stats = {
        "mean": values.mean(0).tolist(),
        "std": values.std(0).tolist(),
        "min": values.min(0).tolist(),
        "max": values.max(0).tolist(),
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
    }
    # The OpenVLA loader reads both keys even when pose is supplied in the prompt.
    return {
        "action": stats,
        "proprio": {key: [] for key in stats},
        "num_transitions": len(values),
        "num_trajectories": len(train_actions),
    }


def write_release(
    output: Path,
    splits: list[str],
    flights: Callable[[str], Iterator[EncodedFlight]],
    metadata: dict,
) -> None:
    assert not output.exists(), output
    records: list[dict] = []
    train_actions: list[np.ndarray] = []

    def examples(split: str) -> Iterator[tuple[str, dict]]:
        for episode, actions, info in flights(split):
            records.append(info)
            if split == "train":
                train_actions.append(actions)
            yield info["id"], episode

    features = tfds.features.FeaturesDict(
        {
            "episode_id": tfds.features.Text(),
            "steps": tfds.features.Dataset(
                {
                    "observation": {
                        "image": tfds.features.Image(
                            shape=(224, 224, 3), encoding_format="png"
                        )
                    },
                    "tick": np.int64,
                    "action": tfds.features.Tensor(shape=(4,), dtype=np.float32),
                    "language_instruction": tfds.features.Text(),
                    "is_first": np.bool_,
                    "is_last": np.bool_,
                    "is_terminal": np.bool_,
                }
            ),
        }
    )
    assert "train" in splits, "Training flights are needed to fit action statistics"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".waypoints-") as temporary:
        stage = Path(temporary) / "release"
        builder = tfds.dataset_builders.AdhocBuilder(
            name=DATASET,
            version=VERSION,
            data_dir=str(stage),
            features=features,
            split_datasets={split: examples(split) for split in splits},
            description="Qualified geometric-controller demonstrations. Single heading-relative waypoint 0.5 seconds ahead.",
        )
        builder.download_and_prepare(
            download_config=tfds.download.DownloadConfig(try_download_gcs=False)
        )
        dump_json(stage / "train_statistics.json", training_statistics(train_actions))
        dump_json(
            stage / "release.json",
            {
                "dataset": DATASET,
                "version": VERSION,
                **metadata,
                "action": ["forward_m", "left_m", "up_m", "delta_yaw_rad"],
                "horizon_s": 0.5,
                "observation_hz": 3,
                "split_episodes": dict(Counter(r["split"] for r in records)),
                "split_examples": {
                    split: sum(r["examples"] for r in records if r["split"] == split)
                    for split in splits
                },
                "files": {
                    str(p.relative_to(stage)): digest(p)
                    for p in sorted(stage.rglob("*"))
                    if p.is_file()
                },
                "episodes": records,
            },
        )
        stage.rename(output)


def export(
    root: Path, output: Path, workers: int, reviewed_catalog: Path | None = None
) -> None:
    assert workers > 0
    flights = qualified_flights(root)
    if reviewed_catalog is not None:
        reviewed = {
            r["episode_id"]: r
            for r in map(json.loads, reviewed_catalog.read_text().splitlines())
        }
        assert set(reviewed) <= {f.label["episode_id"] for f in flights}, (
            "Review refers to an unknown flight"
        )
        flights = [f for f in flights if f.label["episode_id"] in reviewed]
        for flight in flights:
            update = reviewed[flight.label["episode_id"]]
            assert update["reference_sha256"] == flight.source["reference_sha256"]
            flight.label["language"] = update["language"]
        flights = [
            f for f in flights if f.label["language"]["review_status"] == "reviewed"
        ]
        assert all(
            f.label["language"]["reviewer"].strip()
            and f.label["language"]["instruction"].strip()
            for f in flights
        )
    cv2.setNumThreads(1)

    def episodes(split: str) -> Iterator[EncodedFlight]:
        pending = (flight for flight in flights if flight.split == split)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while group := list(islice(pending, workers)):
                yield from pool.map(encode_flight, group)

    write_release(
        output,
        sorted({f.split for f in flights}),
        episodes,
        {
            "source_campaign": root.name,
            "controller": CONTROLLER,
            "physics_hz": 480,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--reviewed-catalog",
        type=Path,
        help="Export only reviewed instructions from a merged episode_catalog JSONL",
    )
    args = parser.parse_args()
    export(args.campaign, args.output, args.workers, args.reviewed_catalog)


if __name__ == "__main__":
    main()
