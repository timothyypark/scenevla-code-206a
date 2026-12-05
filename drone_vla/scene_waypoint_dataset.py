"""Upgrade an audited waypoint release using its original timestamped simulator poses."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

from drone_vla.synthetic_recording import digest, states
from drone_vla.trajectory import dump_json
from drone_vla.waypoint_dataset import measured_actions, read, training_statistics

NAME = "drone_scene_waypoint"
VERSION = "1.0.0"
HORIZON_TICKS = (240, 480, 720)
POSE_KEY = "steps/observation/mocap_pose"


def scene_graph(geometry: dict) -> dict:
    from drone_vln.scene.affordances import Portal
    from drone_vln.scene.belief import ObjectBelief
    from drone_vln.scene.graph import SceneGraph
    from drone_vln.scene.registry import gates_from_report
    from drone_vln.scene.relations import spatial_relations

    objects, _ = gates_from_report(geometry["gate_report"], 0.0)
    graph = SceneGraph(0.0, objects)
    for box in geometry["boxes"]:
        if box["name"].startswith("/World/Objects/"):
            name = box["name"].split("/")[3]
            assert name not in objects
            objects[name] = ObjectBelief(
                name,
                name,
                tuple(box["center"]),
                tuple(2 * x for x in box["half"]),
                None,
                0.0,
                0.0,
                status="observed",
                version=1,
            )
    for aperture in geometry["apertures"]:
        parent = objects[aperture["gate_id"]]
        name = f"{parent.id}.{aperture['opening']}_opening"
        width, _, height = aperture["half"]
        assert parent.yaw is not None and name not in graph.portals
        graph.portals[name] = Portal(
            name,
            parent.id,
            tuple(aperture["center"]),
            parent.yaw,
            2 * width,
            2 * height,
            0.0,
            0.0,
            1,
        )
    graph.relations = spatial_relations(objects, 0.0)
    return graph.to_dict()


def convert_episode(
    example: Any,
    folder: Path,
    info: dict,
    geometry_hash: str,
) -> np.ndarray:
    physx = folder / "physx"
    assert digest(folder / "geometry.json") == geometry_hash
    assert digest(physx / "manifest.json") == info["id"]
    assert digest(physx / "integrity.json") == info["integrity_sha256"]
    assert (
        digest(physx / "state/index.json")
        == read(physx / "integrity.json")["state/index.json"]["sha256"]
    )
    state = states(physx)
    features = example.features.feature
    ticks = np.array(features["steps/tick"].int64_list.value)
    assert ticks[-1] == state["tick"][-1]
    assert np.array_equal(
        ticks[:-1], np.arange(0, ticks[-1] - HORIZON_TICKS[0] + 1, 160)
    )
    count = np.count_nonzero(ticks[:-1] + HORIZON_TICKS[-1] <= ticks[-1])
    assert count > 0 and len(ticks) == info["examples"] + 1
    observed = ticks[:count]
    actions = np.concatenate(
        [measured_actions(state, observed, h) for h in HORIZON_TICKS], axis=1
    )
    old = np.asarray(
        features["steps/action"].float_list.value, dtype=np.float32
    ).reshape(-1, 4)
    np.testing.assert_array_equal(actions[:, :4], old[:count])
    # Keep the real terminal camera observation, with a masked dummy target.
    kept_ticks = np.append(observed, ticks[-1])
    row = np.searchsorted(state["tick"], kept_ticks)
    np.testing.assert_array_equal(state["tick"][row], kept_ticks)
    pose = np.concatenate(
        (state["position"][row], state["orientation_wxyz"][row]), axis=1
    )
    assert np.isfinite(pose).all()
    for key, feature in features.items():
        if key.startswith("steps/") and key != "steps/action":
            values = getattr(feature, feature.WhichOneof("kind")).value
            assert len(values) == len(ticks)
            del values[count:-1]
    features[POSE_KEY].float_list.value.extend(pose.ravel())
    target = features["steps/action"].float_list.value
    del target[:]
    target.extend(actions.ravel())
    target.extend([0.0] * 12)
    return actions


def export(source: Path, campaign: Path, output: Path) -> None:
    assert not output.exists(), output
    release = read(source / "release.json")
    assert (
        release["dataset"],
        release["version"],
        release["physics_hz"],
        release["horizon_s"],
    ) == ("drone_waypoint", "1.0.0", 480, 0.5)
    records = {row["id"]: row for row in release["episodes"]}
    assert (
        len(records) == len(release["episodes"])
        and release["source_campaign"] == campaign.name
    )
    first = release["episodes"][0]
    geometry_file = campaign / first["source"] / "geometry.json"
    geometry_hash = digest(geometry_file)
    geometry = read(geometry_file)
    assert (
        geometry["gate_report"]["layout_sha256"] == first["provenance"]["layout_sha256"]
    )
    graph = scene_graph(geometry)
    original_dir = source / release["dataset"] / release["version"]
    for name in ("features.json", "dataset_info.json"):
        file = original_dir / name
        assert digest(file) == release["files"][str(file.relative_to(source))]
    builder = tfds.builder_from_directory(str(original_dir))
    original = builder.info.features["steps"].feature
    steps = dict(original.items())
    steps["observation"] = {
        **dict(original["observation"].items()),
        "mocap_pose": tfds.features.Tensor(shape=(7,), dtype=np.float32),
    }
    steps["action"] = tfds.features.Tensor(shape=(12,), dtype=np.float32)
    features = tfds.features.FeaturesDict(
        {"episode_id": tfds.features.Text(), "steps": tfds.features.Dataset(steps)}
    )
    seen: set[str] = set()
    train = []
    splits = []
    counts: Counter[str] = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".scene-waypoints-") as temporary:
        stage = Path(temporary) / "release"
        target_dir = stage / NAME / VERSION
        target_dir.mkdir(parents=True)
        dump_json(stage / "scene_graph.json", graph)
        for split, split_info in builder.info.splits.items():
            lengths = []
            size = 0
            for shard in sorted(
                original_dir.glob(f"drone_waypoint-{split}.tfrecord-*")
            ):
                assert digest(shard) == release["files"][str(shard.relative_to(source))]
                dest = target_dir / shard.name.replace("drone_waypoint-", f"{NAME}-", 1)
                episodes = 0
                writer = tf.io.TFRecordWriter(str(dest))
                with writer:
                    for serialized in tf.compat.v1.io.tf_record_iterator(str(shard)):
                        example = tf.train.Example.FromString(serialized)
                        identity = (
                            example.features.feature["episode_id"]
                            .bytes_list.value[0]
                            .decode()
                        )
                        info = records[identity]
                        assert identity not in seen and info["split"] == split
                        assert info["provenance"] == first["provenance"]
                        seen.add(identity)
                        actions = convert_episode(
                            example, campaign / info["source"], info, geometry_hash
                        )
                        if split == "train":
                            train.append(actions)
                        counts[split] += len(actions)
                        info["examples"] = len(actions)
                        payload = example.SerializeToString()
                        writer.write(payload)
                        size += len(payload)
                        episodes += 1
                lengths.append(episodes)
            assert lengths == split_info.shard_lengths
            splits.append(
                tfds.core.SplitInfo(name=split, shard_lengths=lengths, num_bytes=size)
            )
            print(
                f"{split}: {sum(lengths)} flights, {counts[split]} supervised steps",
                flush=True,
            )
        assert seen == records.keys()
        tfds.folder_dataset.write_metadata(
            data_dir=str(target_dir), features=features, split_infos=splits
        )
        dump_json(stage / "train_statistics.json", training_statistics(train))
        del release["horizon_s"]
        dump_json(
            stage / "release.json",
            {
                **release,
                "dataset": NAME,
                "version": VERSION,
                "horizons_s": [0.5, 1.0, 1.5],
                "action": [
                    f"{key}@{h}s" for h in (0.5, 1.0, 1.5) for key in release["action"]
                ],
                "action_frame": "FLU aligned to observation yaw at all horizons",
                "world_frame": "nighttime_net_world",
                "mocap_pose": ["x_m", "y_m", "z_m", "qw", "qx", "qy", "qz"],
                "telemetry_source": "simulated rigid-body pose, world_from_body",
                "scene_graph": "scene_graph.json",
                "map_source": "known static simulator geometry",
                "geometry_sha256": geometry_hash,
                "source_release_sha256": digest(source / "release.json"),
                "split_examples": dict(counts),
                "files": {
                    str(p.relative_to(stage)): digest(p)
                    for p in sorted(stage.rglob("*"))
                    if p.is_file()
                },
            },
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "campaign", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    export(args.source, args.campaign, args.output)
