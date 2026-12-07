"""Check every exported camera observation against its original recorded exposure."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from drone_vla.flight_media import recorded_images
from drone_vla.trajectory import dump_json


def verify(campaign: Path, release: Path, output: Path) -> None:
    manifest = json.loads((release / "release.json").read_text())
    episodes = {row["id"]: row for row in manifest["episodes"]}
    counts = {}
    data = release / manifest["dataset"] / manifest["version"]
    for shard in sorted(data.glob("*.tfrecord-*")):
        for serialized in tf.compat.v1.io.tf_record_iterator(str(shard)):
            fields = tf.train.Example.FromString(serialized).features.feature
            row = episodes.pop(fields["episode_id"].bytes_list.value[0].decode())
            folder = campaign / row["source"] / "physx"
            ticks = fields["steps/tick"].int64_list.value
            images = fields["steps/observation/image"].bytes_list.value
            by_tick = dict(zip(ticks, images, strict=True))
            assert len(by_tick) == row["examples"] + 1
            frames = [
                json.loads(line)
                for line in (folder / "frames.jsonl").read_text().splitlines()
            ]
            # The lossless archive records a checksum for each decoded BGR frame.
            for frame, bgr in zip(frames, recorded_images(folder, frames), strict=True):
                if frame["tick"] in by_tick:
                    encoded = np.frombuffer(by_tick.pop(frame["tick"]), dtype=np.uint8)
                    saved = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                    expected = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
                    np.testing.assert_array_equal(
                        saved, expected, err_msg=f"{row['source']} tick {frame['tick']}"
                    )
            assert not by_tick
            counts[row["source"]] = {
                "recorded_frames": len(frames),
                "exported": len(ticks),
            }
    assert not episodes and len(counts) == len(manifest["episodes"])
    dump_json(output, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.campaign, args.release, args.output)
