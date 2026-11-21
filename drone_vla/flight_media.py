"""Lossless flight RGB storage with pixel-verified conversion and review video."""

import json
import subprocess
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import dump_json


def video_frames(path: Path) -> Iterator[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened(), path
    try:
        while True:
            ok, pixels = capture.read()
            if not ok:
                break
            yield pixels
    finally:
        capture.release()


def recorded_images(folder: Path, rows: list[dict[str, Any]]) -> Iterator[np.ndarray]:
    """Decode BGR pixels from retained PNG recordings or a verified lossless archive."""
    media_path = folder / "media.json"
    if media_path.exists():
        media = json.loads(media_path.read_text())
        assert digest(folder / media["path"]) == media["sha256"]
        assert len(media["frames"]) == len(rows)
        for row, pixels, expected in zip(
            rows, video_frames(folder / media["path"]), media["frames"], strict=True
        ):
            assert row["frame_id"] == expected["frame_id"]
            assert sha256(pixels.tobytes()).hexdigest() == expected["bgr_sha256"]
            yield pixels
    else:
        for row in rows:
            pixels = cv2.imread(str(folder / row["image"]))
            assert pixels is not None
            yield pixels


def pack_episode(episode: Path) -> dict[str, Any]:
    """Convert a newly collected episode; remove PNGs only after exact comparison."""
    folder = episode / "physx"
    rows = [
        json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()
    ]
    manifest = json.loads((folder / "manifest.json").read_text())
    fps = manifest["mission"]["rates"]["capture_hz"]
    complete = json.loads((folder / "flight_complete.json").read_text())
    original_hash = digest(folder / "integrity.json")
    assert complete["integrity_sha256"] == original_hash
    inventory = json.loads((folder / "integrity.json").read_text())
    assert not (folder / "media.json").exists()
    target = folder / "rgb.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-framerate",
            str(fps),
            "-i",
            str(folder / "images/%08d.png"),
            "-c:v",
            "libx264rgb",
            "-crf",
            "0",
            "-preset",
            "veryfast",
            "-threads",
            "2",
            str(target),
        ],
        check=True,
    )
    records = []
    for row, decoded in zip(rows, video_frames(target), strict=True):
        path = folder / row["image"]
        assert path.parent == folder / "images"
        assert digest(path) == inventory[row["image"]]["sha256"]
        original = cv2.imread(str(path))
        assert original is not None and np.array_equal(original, decoded)
        records.append(
            {
                "frame_id": row["frame_id"],
                "bgr_sha256": sha256(decoded.tobytes()).hexdigest(),
                "source_png_sha256": inventory[row["image"]]["sha256"],
            }
        )
    media = {
        "schema": "lossless_flight_rgb_v1",
        "path": target.name,
        "sha256": digest(target),
        "codec": "libx264rgb_crf0",
        "fps": fps,
        "source_integrity_sha256": original_hash,
        "frames": records,
        "original_png_bytes": sum(inventory[row["image"]]["bytes"] for row in rows),
        "archive_bytes": target.stat().st_size,
        "exact_decoded_pixels_verified": True,
    }
    dump_json(folder / "media.json", media)
    # All original pixel arrays and the encoded archive were checked above.
    for row in rows:
        (folder / row["image"]).unlink()
        inventory.pop(row["image"])
    (folder / "images").rmdir()
    for path in (target, folder / "media.json"):
        inventory[path.name] = {"sha256": digest(path), "bytes": path.stat().st_size}
    dump_json(folder / "integrity.json", inventory)
    complete["integrity_sha256"] = digest(folder / "integrity.json")
    dump_json(folder / "flight_complete.json", complete)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-i",
            str(target),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "2",
            "-movflags",
            "+faststart",
            str(episode / "review.mp4"),
        ],
        check=True,
    )
    return media
