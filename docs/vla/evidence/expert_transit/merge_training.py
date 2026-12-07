"""Create one TFDS root for continuing training on the old and new recordings."""

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import tensorflow_datasets as tfds

from docs.vla.evidence.expert_pilot.check_tokens import actions
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import dump_json
from drone_vla.waypoint_dataset import training_statistics


def merge(old: Path, new: Path, output: Path) -> None:
    roots = (old, new)
    manifests = [json.loads((p / "release.json").read_text()) for p in roots]
    base, other = manifests
    assert base["dataset"] == other["dataset"] and base["version"] == other["version"]
    assert digest(old / "scene_graph.json") == digest(new / "scene_graph.json")
    folder = Path(base["dataset"]) / base["version"]
    builders = [tfds.builder_from_directory(str(p / folder)) for p in roots]
    assert builders[0].info.features.to_json() == builders[1].info.features.to_json()
    episodes = [
        {**row, "source_campaign": m["source_campaign"]}
        for m in manifests
        for row in m["episodes"]
    ]
    assert len(episodes) == len({row["id"] for row in episodes})
    counts = Counter()
    for row in episodes:
        counts[row["split"]] += row["examples"]
    assert not output.exists()
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "release"
        target = stage / folder
        target.mkdir(parents=True)
        splits = []
        for split in sorted(counts):
            files = []
            lengths = []
            size = 0
            for root, manifest, builder in zip(roots, manifests, builders, strict=True):
                if split not in builder.info.splits:
                    continue
                info = builder.info.splits[split]
                source = sorted((root / folder).glob(f"*-{split}.tfrecord-*"))
                assert len(source) == len(info.shard_lengths)
                lengths.extend(info.shard_lengths)
                size += info.num_bytes
                for shard in source:
                    assert (
                        digest(shard) == manifest["files"][str(shard.relative_to(root))]
                    )
                    files.append(shard)
            for i, path in enumerate(files):
                dest = (
                    target
                    / f"{base['dataset']}-{split}.tfrecord-{i:05}-of-{len(files):05}"
                )
                try:
                    os.link(path, dest)
                except OSError:
                    shutil.copyfile(path, dest)
            splits.append(
                tfds.core.SplitInfo(name=split, shard_lengths=lengths, num_bytes=size)
            )
        tfds.folder_dataset.write_metadata(
            data_dir=str(target), features=builders[0].info.features, split_infos=splits
        )
        shutil.copyfile(old / "scene_graph.json", stage / "scene_graph.json")
        dump_json(
            stage / "train_statistics.json",
            training_statistics([a for p in roots for a in actions(p, "train")]),
        )
        report = {
            **base,
            "source_campaign": "combined",
            "episodes": episodes,
            "source_release_sha256": [digest(p / "release.json") for p in roots],
            "split_episodes": dict(Counter(r["split"] for r in episodes)),
            "split_examples": dict(counts),
            "files": {
                str(p.relative_to(stage)): digest(p)
                for p in sorted(stage.rglob("*"))
                if p.is_file()
            },
        }
        dump_json(stage / "release.json", report)
        stage.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("old", "new", "output"):
        p.add_argument(field, type=Path)
    a = p.parse_args()
    merge(a.old, a.new, a.output)
