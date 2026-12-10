"""Assemble the three comparisons from four saved feeds and verify their decoded panels."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from docs.vla.evidence.ben_checkpoint_comparison.render_views import (
    FPS,
    HEIGHT,
    MEDIA,
    WIDTH,
    Flight,
    flights,
)

HEADER, FOOTER = 42, 36


def combine(
    left: Path, right: Path, counts: tuple[int, int], instruction: str, dest: Path
) -> None:
    if dest.exists():
        return
    longest = max(counts)
    filters = []
    for idx, frames in enumerate(counts):
        hold = longest - frames
        label = f"[{idx}:v]setsar=1"
        if hold:
            label += (
                f",tpad=stop_mode=clone:stop={hold},drawtext=font=DejaVu Sans:"
                f"text='Flight ended':fontcolor=white:fontsize=16:x=w-tw-12:y=h-26:enable='gte(n,{frames})'"
            )
        filters.append(label + f"[lane{idx}]")
    with tempfile.TemporaryDirectory() as tmp:
        title = Path(tmp) / "title.txt"
        title.write_text(instruction)
        filters.append(
            f"[lane0][lane1]hstack=inputs=2,pad=iw:ih+{HEADER}:0:{HEADER}:color=0x172027,"
            f"drawtext=font=DejaVu Sans:textfile={title}:fontsize=20:fontcolor=white:x=12:y=9[out]"
        )
        staging = dest.with_suffix(".partial.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-threads",
                "2",
                "-i",
                str(left),
                "-threads",
                "2",
                "-i",
                str(right),
                "-filter_complex_threads",
                "2",
                "-filter_complex",
                ";".join(filters),
                "-map",
                "[out]",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(staging),
            ],
            check=True,
        )
        staging.replace(dest)


def verify_video(path: Path, count: int, width: int, height: int) -> None:
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"][0]
    assert info["codec_name"] == "h264" and (info["width"], info["height"]) == (
        width,
        height,
    ), path
    assert info["r_frame_rate"] == info["avg_frame_rate"] == f"{FPS}/1", path
    assert int(info["nb_frames"]) == int(info["nb_read_frames"]) == count, path


def frame(video: cv2.VideoCapture, idx: int) -> np.ndarray:
    video.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, img = video.read()
    assert ok
    return img


def verify_layout(
    path: Path, lanes: tuple[Path, Path], counts: tuple[int, int]
) -> None:
    video = cv2.VideoCapture(str(path))
    sources = [cv2.VideoCapture(str(source)) for source in lanes]
    try:
        for idx in (0, min(counts) // 2, max(counts) - 1):
            img = frame(video, idx)
            for col, (src, n) in enumerate(zip(sources, counts, strict=True)):
                expected = frame(src, min(idx, n - 1))
                # Exclude the right of the footer, where the shorter lane gets its end label.
                panel = img[HEADER:, col * WIDTH : (col + 1) * WIDTH]
                for area in (np.s_[:HEIGHT, :], np.s_[HEIGHT:, : WIDTH // 2]):
                    mae = np.mean(cv2.absdiff(panel[area], expected[area]))
                    assert mae < 4.5, (path, idx, col, mae)
    finally:
        video.release()
        for src in sources:
            src.release()


def make_group(drone: Flight, astra: Flight) -> tuple[str, str]:
    assert (
        drone.backend == "openvla"
        and astra.backend == "codex"
        and drone.slug == astra.slug
    )
    d, a = len(drone.times), len(astra.times)
    views = [
        (drone.source("first-person"), drone.source("world"), (d, d), "1-DroneVLN"),
        (drone.source("world"), astra.source("world"), (d, a), "2-worlds"),
        (astra.source("first-person"), astra.source("world"), (a, a), "3-Astra"),
    ]
    folder = drone.media / drone.slug
    for f in (drone, astra):
        for view in ("first-person", "world"):
            verify_video(f.source(view), len(f.times), WIDTH, HEIGHT + FOOTER)
    for left, right, counts, name in views:
        dest = folder / f"{name}.mp4"
        combine(left, right, counts, drone.instruction, dest)
        verify_video(dest, max(counts), 2 * WIDTH, HEADER + HEIGHT + FOOTER)
        verify_layout(dest, (left, right), counts)
    print("VERIFIED", drone.slug, flush=True)
    return drone.slug, drone.instruction


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ready-only",
        action="store_true",
        help="Process only task groups with all four source feeds on disk",
    )
    args = p.parse_args()
    runs = flights()
    complete = []
    for drone, astra in zip(runs[::2], runs[1::2], strict=True):
        if args.ready_only and not all(
            f.source(v).exists()
            for f in (drone, astra)
            for v in ("first-person", "world")
        ):
            continue
        complete.append(make_group(drone, astra))
    if len(complete) == 9:
        assert len(list(MEDIA.rglob("*.mp4"))) == 63
        lines = [
            "# Matched flights at 30 fps",
            "",
            "The columns give the left and right panels in playback order. Each folder also contains the four individually labeled source feeds. All views replay the measured poses at 1× simulation speed. The shorter flight holds its last pose in the world comparison.",
            "",
            "| Recorded mission | DroneVLN first person + world | DroneVLN world + Astra world | Astra first person + world | Four source feeds |",
            "|---|---|---|---|---|",
        ]
        for slug, instruction in complete:
            label = instruction.rstrip(".")
            if slug.startswith("recovery_"):
                label += " (offset start)"
            lines.append(
                f"| {label} | [Watch]({slug}/1-DroneVLN.mp4) | [Watch]({slug}/2-worlds.mp4) | [Watch]({slug}/3-Astra.mp4) | [Sources]({slug}/sources/) |"
            )
        (MEDIA / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
