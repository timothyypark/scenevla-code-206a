"""Exercise temporal sampling with decoded pixels and fully available horizon labels."""

from pathlib import Path

import cv2
import numpy as np

from drone_vla.waypoint_eval import sampled_frames


def test_stratified_frames_use_distinct_eligible_ticks(tmp_path: Path) -> None:
    rows: list[dict] = []
    for i in range(30):
        name = f"{i}.png"
        assert cv2.imwrite(str(tmp_path / name), np.full((4, 4, 3), i, dtype=np.uint8))
        rows.append({"frame_id": i, "tick": i * 80, "image": name})
    last_tick = rows[-1]["tick"]
    frames = list(
        sampled_frames(tmp_path, rows, last_tick, 4, np.random.default_rng(73))
    )
    eligible = [
        row["frame_id"]
        for row in rows
        if row["tick"] % 160 == 0 and row["tick"] + 720 <= last_tick
    ]
    edges = np.linspace(0, len(eligible), 5, dtype=int)
    assert len(frames) == 4
    for (row, pixels), lo, hi in zip(frames, edges[:-1], edges[1:], strict=True):
        assert row["frame_id"] in eligible[lo:hi]
        assert np.all(pixels == row["frame_id"])
