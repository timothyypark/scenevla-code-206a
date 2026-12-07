"""Verify a scene-waypoint release and reconstruct its first three world targets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds


def inspect(release: Path) -> None:
    manifest = json.loads((release / "release.json").read_text())
    for name, expected in manifest["files"].items():
        with (release / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, name
    graph = json.loads((release / manifest["scene_graph"]).read_text())
    builder = tfds.builder_from_directory(
        str(release / manifest["dataset"] / manifest["version"])
    )
    episode = next(iter(builder.as_dataset(split="train")))
    step = next(iter(episode["steps"]))
    pose = step["observation"]["mocap_pose"].numpy()
    assert pose.shape == (7,) and step["observation"]["image"].shape == (224, 224, 3)
    xyz, (w, x, y, z) = pose[:3], pose[3:]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = np.cos(yaw), np.sin(yaw)
    action = step["action"].numpy().reshape(3, 4)
    world_xyz = xyz + action[:, :3] @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    world_yaw = np.angle(np.exp(1j * (yaw + action[:, 3])))
    print(
        json.dumps(
            {
                "instruction": step["language_instruction"].numpy().decode(),
                "world_xyz_wxyz": pose.tolist(),
                "scene_objects": [r["id"] for r in graph["objects"]],
                "horizons_s": [0.5, 1, 1.5],
                "world_xyz_yaw_rad": np.column_stack((world_xyz, world_yaw)).tolist(),
                "split_examples": manifest["split_examples"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    inspect(parser.parse_args().release)
