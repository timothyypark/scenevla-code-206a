"""Lossless flight RGB storage with pixel-verified conversion and review video."""

import json
import subprocess
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np

from drone_vla.synthetic_recording import Recording, digest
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


def archive_command(path: Path, source: list[str]) -> list[str]:
    return [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        *source,
        "-c:v",
        "libx264rgb",
        "-crf",
        "0",
        "-preset",
        "veryfast",
        "-threads",
        "2",
        str(path),
    ]


def make_review(episode: Path) -> None:
    target = episode / "review.mp4"
    if target.is_file():
        return
    with TemporaryDirectory(dir=episode) as temporary:
        review = Path(temporary) / target.name
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-n",
                "-i",
                str(episode / "physx/rgb.mkv"),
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
                str(review),
            ],
            check=True,
        )
        review.rename(target)


class ArchiveRecording(Recording):
    """Write native camera samples to the first-generation lossless RGB archive."""

    def __init__(self, folder: Path, manifest: dict[str, Any]) -> None:
        self.fps = manifest["mission"]["rates"]["capture_hz"]
        width, height = manifest["camera"]["resolution"]
        self.path = folder / "rgb.mkv"
        self.records: list[dict[str, Any]] = []
        self.encoder = subprocess.Popen(
            archive_command(
                self.path,
                [
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-video_size",
                    f"{width}x{height}",
                    "-framerate",
                    str(self.fps),
                    "-i",
                    "pipe:0",
                ],
            ),
            stdin=subprocess.PIPE,
        )
        super().__init__(folder, manifest)

    def write_frame(self, rgb: np.ndarray, metadata: dict[str, Any]) -> None:
        assert self.encoder.stdin is not None
        pixels = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        assert pixels.dtype == np.uint8
        bgr_bytes = pixels.tobytes()
        self.encoder.stdin.write(bgr_bytes)
        self.records.append(
            {
                "frame_id": metadata["frame_id"],
                "bgr_sha256": sha256(bgr_bytes).hexdigest(),
            }
        )

    def finish_images(self) -> None:
        super().finish_images()
        assert self.encoder.stdin is not None
        if self.encoder.stdin.closed:
            return
        self.encoder.stdin.close()
        assert self.encoder.wait() == 0 and not self.error
        for record, decoded in zip(self.records, video_frames(self.path), strict=True):
            assert record["bgr_sha256"] == sha256(decoded.tobytes()).hexdigest()
        assert self.records
        dump_json(
            self.folder / "media.json",
            {
                "schema": "lossless_flight_rgb_v1",
                "path": self.path.name,
                "sha256": digest(self.path),
                "codec": "libx264rgb_crf0",
                "fps": self.fps,
                "source": "captured_rgb",
                "frames": self.records,
                "archive_bytes": self.path.stat().st_size,
                "exact_decoded_pixels_verified": True,
            },
        )


def pack_episode(episode: Path) -> dict[str, Any]:
    """Add a verified archive and review video alongside the original PNGs and receipts."""
    folder = episode / "physx"
    rows = [
        json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()
    ]
    fps = json.loads((folder / "manifest.json").read_text())["mission"]["rates"][
        "capture_hz"
    ]
    original_hash = digest(folder / "integrity.json")
    assert (
        json.loads((folder / "flight_complete.json").read_text())["integrity_sha256"]
        == original_hash
    )
    inventory = json.loads((folder / "integrity.json").read_text())
    assert not (folder / "media.json").exists()
    target = folder / "rgb.mkv"
    with TemporaryDirectory(dir=folder) as temporary:
        # An interrupted previous attempt may have left a complete archive to verify.
        archive = target if target.exists() else Path(temporary) / target.name
        if not archive.exists():
            subprocess.run(
                archive_command(
                    archive,
                    ["-framerate", str(fps), "-i", str(folder / "images/%08d.png")],
                ),
                check=True,
            )
        records = []
        for row, decoded in zip(rows, video_frames(archive), strict=True):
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
        if archive != target:
            archive.rename(target)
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
    make_review(episode)
    return media
