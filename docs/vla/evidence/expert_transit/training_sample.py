"""Select a train-only, phase-balanced sample for a workstation checkpoint comparison."""

import argparse
import json
from collections import defaultdict
from itertools import chain
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tensorflow as tf

from docs.vla.evidence.expert_pilot.check_tokens import actions
from drone_vla.waypoint_dataset import read, training_statistics


def sample(old: Path, new: Path, source: Path, output: Path) -> None:
    rng = np.random.default_rng(8026)
    reservoir = defaultdict(list)
    seen = defaultdict(int)
    for label, root in (("original", old), ("continuous", new)):
        m = read(root / "release.json")
        campaign = source / m["source_campaign"]
        if m["source_campaign"] == "first64":
            campaign = source / "ben_continuous_256_v1" / "first64"
        rows = {r["id"]: r for r in m["episodes"] if r["split"] == "train"}
        folder = root / m["dataset"] / m["version"]
        for shard in sorted(folder.glob("*-train.tfrecord-*")):
            for entry in tf.compat.v1.io.tf_record_iterator(str(shard)):
                f = tf.train.Example.FromString(entry).features.feature
                episode = f["episode_id"].bytes_list.value[0].decode()
                r = rows.pop(episode)
                phases = read(campaign / r["source"] / "mission.json")["phases"]
                ends = [p["end_s"] for p in phases]
                ticks = np.array(f["steps/tick"].int64_list.value[:-1])
                indices = np.minimum(
                    np.searchsorted(ends, ticks / 480, side="right"), len(phases) - 1
                )
                targets = np.array(f["steps/action"].float_list.value).reshape(-1, 12)
                poses = np.array(
                    f["steps/observation/mocap_pose"].float_list.value
                ).reshape(-1, 7)
                for i, ix in enumerate(indices):
                    kind = phases[ix]["kind"]
                    group = (
                        "passage"
                        if kind == "gate_cross"
                        else "alignment"
                        if kind in ("gate_align", "gate_observe")
                        else "settle"
                        if kind in ("terminal_hover", "stop", "observe", "reobserve")
                        else "transit"
                    )
                    key = (label, group)
                    seen[key] += 1
                    # Reservoir sampling keeps long TFRecord shards from dominating by file order.
                    slot = (
                        len(reservoir[key])
                        if len(reservoir[key]) < 128
                        else int(rng.integers(seen[key]))
                    )
                    if slot >= 128:
                        continue
                    img = f["steps/observation/image"].bytes_list.value[i]
                    row = {
                        "episode": episode,
                        "tick": int(ticks[i]),
                        "source": label,
                        "phase": group,
                        "pose": poses[i].tolist(),
                        "action": targets[i].tolist(),
                        "instruction": f["steps/language_instruction"]
                        .bytes_list.value[i]
                        .decode(),
                    }
                    if slot == len(reservoir[key]):
                        reservoir[key].append((row, img))
                    else:
                        reservoir[key][slot] = (row, img)
        assert not rows
    stats = training_statistics(
        list(chain(actions(old, "train"), actions(new, "train")))
    )
    assert len(reservoir) == 8
    with ZipFile(output, "w") as z:
        records = []
        for items in reservoir.values():
            for row, img in items:
                row["image"] = f"frames/{len(records):05}.png"
                z.writestr(row["image"], img)
                records.append(row)
        z.writestr("examples.json", json.dumps(records))
        z.writestr("train_statistics.json", json.dumps(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "new", "campaigns", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    sample(a.old, a.new, a.campaigns, a.output)
