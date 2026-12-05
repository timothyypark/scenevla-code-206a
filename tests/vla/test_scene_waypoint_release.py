"""Verify every stored scene-conditioned example against its v1 image and flight trace."""

import json
import os
from pathlib import Path

import numpy as np
import pytest


def test_scene_waypoint_release() -> None:
    if "VLA_SCENE_SOURCE" not in os.environ:
        pytest.skip(
            "Set VLA_SCENE_SOURCE, VLA_WAYPOINT_CAMPAIGN and VLA_WAYPOINT_RELEASE"
        )
    import tensorflow as tf
    from scipy.spatial.transform import Rotation

    from drone_vla.synthetic_recording import digest, states

    source = Path(os.environ["VLA_SCENE_SOURCE"])
    release = Path(os.environ["VLA_WAYPOINT_RELEASE"])
    campaign = Path(os.environ["VLA_WAYPOINT_CAMPAIGN"])
    manifest = json.loads((release / "release.json").read_text())
    assert digest(source / "release.json") == manifest["source_release_sha256"]
    records = {item["id"]: item for item in manifest["episodes"]}
    graph = json.loads((release / manifest["scene_graph"]).read_text())
    geometry = json.loads(
        (campaign / manifest["episodes"][0]["source"] / "geometry.json").read_text()
    )
    assert graph["schema"] == "object_affordance_graph_v1"
    portals = {p["id"]: p for p in graph["portals"]}
    assert len(portals) == len(geometry["apertures"])
    for opening in geometry["apertures"]:
        portal = portals[f"{opening['gate_id']}.{opening['opening']}_opening"]
        assert portal["object_id"] == opening["gate_id"]
        np.testing.assert_allclose(portal["center"], opening["center"])
        np.testing.assert_allclose(
            [np.cos(portal["yaw"]), np.sin(portal["yaw"])],
            np.asarray(opening["rotation"])[:2, 1],
            atol=1e-6,
        )
    for file, checksum in manifest["files"].items():
        assert digest(release / file) == checksum
    training = []
    seen = set()
    counts = {name: 0 for name in manifest["split_examples"]}
    for file in sorted(release.glob("drone_scene_waypoint/1.0.0/*.tfrecord-*")):
        original = (
            source
            / "drone_waypoint/1.0.0"
            / file.name.replace("drone_scene_waypoint", "drone_waypoint")
        )
        split = file.name.split(".")[0].split("-")[-1]
        for new_bytes, old_bytes in zip(
            tf.compat.v1.io.tf_record_iterator(str(file)),
            tf.compat.v1.io.tf_record_iterator(str(original)),
            strict=True,
        ):
            new = tf.train.Example.FromString(new_bytes).features.feature
            old = tf.train.Example.FromString(old_bytes).features.feature
            identity = new["episode_id"].bytes_list.value[0].decode()
            assert new["episode_id"] == old["episode_id"] and identity not in seen
            seen.add(identity)
            record = records[identity]
            assert record["split"] == split
            state = states(campaign / record["source"] / "physx")
            ticks = np.asarray(new["steps/tick"].int64_list.value)
            end = state["tick"][-1]
            np.testing.assert_array_equal(
                ticks, np.append(np.arange(0, end - 720 + 1, 160), end)
            )
            ids = np.searchsorted(old["steps/tick"].int64_list.value, ticks)
            for key in ("observation/image", "language_instruction"):
                previous = old["steps/" + key].bytes_list.value
                assert list(new["steps/" + key].bytes_list.value) == [
                    previous[i] for i in ids
                ]
            n = len(ticks) - 1
            for key, active in [("is_first", 0), ("is_last", n), ("is_terminal", n)]:
                np.testing.assert_array_equal(
                    new["steps/" + key].int64_list.value, np.arange(n + 1) == active
                )
            assert n == record["examples"]
            counts[split] += n
            pose = np.asarray(
                new["steps/observation/mocap_pose"].float_list.value
            ).reshape(-1, 7)
            row = np.searchsorted(state["tick"], ticks)
            np.testing.assert_array_equal(
                pose,
                np.column_stack(
                    (state["position"][row], state["orientation_wxyz"][row])
                ).astype(np.float32),
            )
            actions = np.asarray(new["steps/action"].float_list.value).reshape(-1, 3, 4)
            np.testing.assert_array_equal(actions[-1], np.zeros((3, 4)))
            yaw = Rotation.from_quat(
                state["orientation_wxyz"][:, [1, 2, 3, 0]]
            ).as_euler("ZYX")[:, 0]
            heading = Rotation.from_euler("z", yaw[row[:-1], None])
            for i, horizon in enumerate([240, 480, 720]):
                future = np.searchsorted(state["tick"], ticks[:-1] + horizon)
                np.testing.assert_array_equal(
                    state["tick"][future], ticks[:-1] + horizon
                )
                target = actions[:-1, i]
                np.testing.assert_allclose(
                    state["position"][row[:-1]] + heading.apply(target[:, :3]),
                    state["position"][future],
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    np.exp(1j * (yaw[row[:-1]] + target[:, 3])),
                    np.exp(1j * yaw[future]),
                    atol=1e-6,
                )
            if split == "train":
                training.append(actions[:-1].reshape(n, 12))
    assert seen == records.keys() and counts == manifest["split_examples"]
    stats = json.loads((release / "train_statistics.json").read_text())
    assert counts["train"] == stats["num_transitions"]
    np.testing.assert_allclose(
        np.quantile(np.concatenate(training), [0.01, 0.99], axis=0),
        [stats["action"]["q01"], stats["action"]["q99"]],
    )
