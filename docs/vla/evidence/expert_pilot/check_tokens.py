"""Measure action quantization on the pilot using frozen and combined training ranges."""

import argparse
from collections.abc import Iterator
from itertools import chain
from pathlib import Path

import numpy as np
import tensorflow as tf

from docs.vla.evidence.ben_flights.analyze import save_csv
from drone_vla.trajectory import dump_json
from drone_vla.waypoint_dataset import read, training_statistics


def actions(release: Path, split: str) -> Iterator[np.ndarray]:
    manifest = read(release / "release.json")
    group = {r["id"]: r for r in manifest["episodes"] if r["split"] == split}
    for shard in sorted(
        (release / manifest["dataset"] / manifest["version"]).glob(
            f"*-{split}.tfrecord-*"
        )
    ):
        for raw in tf.compat.v1.io.tf_record_iterator(str(shard)):
            f = tf.train.Example.FromString(raw).features.feature
            row = group.pop(f["episode_id"].bytes_list.value[0].decode())
            target = np.array(
                f["steps/action"].float_list.value, dtype=np.float32
            ).reshape(-1, 12)
            assert len(target) == row["examples"] + 1 and np.all(target[-1] == 0)
            yield target[:-1]
    assert not group


def check(original: Path, pilot: Path, checkpoint_stats: Path, output: Path) -> None:
    mixed = training_statistics(
        list(chain(actions(original, "train"), actions(pilot, "train")))
    )
    output.mkdir(exist_ok=True, parents=True)
    dump_json(output / "combined-train-statistics.json", mixed)
    fixed = read(checkpoint_stats)["drone_scene_waypoint"]["action"]
    rows = []
    for split in ("train", "val", "test"):
        data = np.concatenate(list(actions(pilot, split)))
        for decoder, stats in (
            ("checkpoint", fixed),
            ("combined_train", mixed["action"]),
        ):
            low, high = (np.array(stats[k]) for k in ("q01", "q99"))
            # The checkpoint tokenizer uses 256 edges and 255 decodable centers.
            width = (high - low) / 255
            center = np.clip(np.floor((data - low) / width), 0, 254) + 0.5
            decoded = low + center * width
            for i, h in enumerate((0.5, 1.0, 1.5)):
                for j, axis in enumerate(("forward_m", "left_m", "up_m", "yaw_rad")):
                    k = 4 * i + j
                    error = abs(decoded[:, k] - data[:, k])
                    rows.append(
                        {
                            "split": split,
                            "decoder": decoder,
                            "horizon_s": h,
                            "component": axis,
                            "windows": len(data),
                            "outside_pct": 100
                            * float(
                                np.mean((data[:, k] < low[k]) | (data[:, k] > high[k]))
                            ),
                            "bin_width": float(width[k]),
                            "mean_abs_error": float(error.mean()),
                            "p95_abs_error": float(np.percentile(error, 95)),
                            "max_abs_error": float(error.max()),
                        }
                    )
    save_csv(output / "token-roundtrip.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("checkpoint_stats", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check(args.original, args.pilot, args.checkpoint_stats, args.output)
