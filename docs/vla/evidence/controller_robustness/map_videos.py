"""Build paired display videos from saved model inputs, using their simulation timestamps."""

import argparse
import json
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from drone_vla.replay_map import FlightTrack, ReplayMap, label
from drone_vla.waypoint_policy import scene_map

ROOT = Path("outputs/waypoint_validation")
FPS = 12
SIM_HZ = 50
PANEL, HEIGHT = 576, 674


@dataclass
class Lane:
    track: FlightTrack
    ticks: np.ndarray
    images: list[Path]
    end: int
    outcome: str

    @classmethod
    def read(cls, model: str, folder: Path, row: dict, provenance: dict) -> "Lane":
        report = json.loads((folder / "report.json").read_text())
        assert report["backend"] == model and report["seed"] == row["seed"]
        assert report["instruction"] == row["instruction"]
        for key in ("scene_sha256", "layout_sha256", "composite_sha256"):
            assert report["provenance"][key] == provenance[key]
        track = FlightTrack.read(folder)
        ticks, images = [], []
        for request in sorted((folder / "requests").glob("*.request.json")):
            data = json.loads(request.read_text())
            i = track.index(data["stamp"])
            assert (
                data["index"] == len(ticks)
                and data["instruction"] == row["instruction"]
            )
            assert abs(track.time[i] - data["stamp"]) < 1e-6
            assert np.allclose(track.position[i], data["pose"][:3], atol=1e-6, rtol=0)
            ticks.append(round(data["stamp"] * SIM_HZ))
            images.append(request.with_suffix("").with_suffix(".png"))
        assert (
            len(ticks) == report["requests"]
            and len(ticks) > 0
            and np.all(np.diff(ticks) > 0)
        )
        score = row[model]
        outcome = "Pass" if score["success"] else "Miss"
        if score["collision"]:
            outcome = "Contact / clearance"
        end = round(report["simulation_s"] * SIM_HZ)
        assert ticks[-1] < end
        return cls(track, np.array(ticks), images, end, outcome)


def encode_views(
    lanes: list[Lane],
    graph: dict,
    trial: dict,
    output: Path,
    displays: tuple[str, ...],
    view: tuple[int, ...],
    speed: float = 8,
) -> int:
    """Render the requested lanes on their common simulation clock, using original pixels."""
    chart = ReplayMap(graph, [lane.track for lane in lanes], 184, 148)
    width = PANEL * len(view)
    base = np.full((HEIGHT, width, 3), (33, 27, 21), np.uint8)
    # The map shares world bounds even when rendering just one backend's clip.
    for j, line in enumerate(textwrap.wrap(trial["instruction"], width=56 * len(view))):
        label(base, line, (10, 24 + 23 * j), 0.56)
    for column, n in enumerate(view):
        label(base, displays[n], (column * PANEL + 8, 78), 0.66)
    clock = np.unique(
        np.concatenate([np.r_[lanes[n].ticks, lanes[n].end] for n in view])
    )
    last = dict.fromkeys(view, -1)
    panels: dict[int, np.ndarray] = {}
    count = 0
    command = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        with encoder.stdin as pipe:
            for j, tick in enumerate(clock):
                frame = base.copy()
                for column, n in enumerate(view):
                    lane = lanes[n]
                    x = column * PANEL
                    k = int(lane.ticks.searchsorted(tick, side="right")) - 1
                    if k < 0:
                        continue
                    if k != last[n]:
                        image = cv2.imread(str(lane.images[k]))
                        assert image is not None and image.shape == (224, 224, 3)
                        panel = cv2.resize(
                            image, (560, 560), interpolation=cv2.INTER_LINEAR
                        )
                        stamp = lane.ticks[k] / SIM_HZ
                        panel[-154:-6, -190:-6] = chart.frame(n, stamp)
                        panels[n], last[n] = panel, k
                    frame[88:648, x + 8 : x + 568] = panels[n]
                    label(
                        frame,
                        f"Camera {lane.ticks[k] / SIM_HZ:.2f} s",
                        (x + 8, 668),
                        0.46,
                    )
                    if tick >= lane.end:
                        label(
                            frame,
                            f"{lane.outcome} at {lane.end / SIM_HZ:.1f} s",
                            (x + 310, 78),
                            0.48,
                        )
                label(frame, f"Sim {tick / SIM_HZ:.2f} s", (width - 125, 668), 0.46)
                duration = (
                    FPS
                    if j + 1 == len(clock)
                    else max(1, round((clock[j + 1] - tick) * FPS / (speed * SIM_HZ)))
                )
                pixels = frame.tobytes()
                for _ in range(duration):
                    pipe.write(pixels)
                count += duration
        assert encoder.wait() == 0
    return count


def join_chapters(entries: list[tuple[Path, str, int]], output: Path) -> None:
    """Concatenate encoded clips losslessly and use their actual frame counts as boundaries."""
    entries_text = []
    metadata = [";FFMETADATA1"]
    frame = 0
    for path, title, count in entries:
        filename = path.resolve().as_posix().replace("'", "'\\''")
        entries_text.append(f"file '{filename}'")
        metadata.extend(
            [
                "[CHAPTER]",
                f"TIMEBASE=1/{FPS}",
                f"START={frame}",
                f"END={frame + count}",
                f"title={title}",
            ]
        )
        frame += count
    with tempfile.TemporaryDirectory() as temporary:
        listing = Path(temporary) / "clips.ffconcat"
        chapters = Path(temporary) / "chapters.ffmeta"
        listing.write_text("\n".join(entries_text) + "\n")
        chapters.write_text("\n".join(metadata) + "\n")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-i",
                str(chapters),
                "-map",
                "0:v",
                "-map_metadata",
                "1",
                "-map_chapters",
                "1",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output",
        type=Path,
        help="Fresh output directory for clips and the chaptered MP4",
    )
    parser.add_argument(
        "--release",
        type=Path,
        default=Path("outputs/datasets/controller_scene_waypoints_1000_v1"),
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    graph = scene_map(args.release)
    provenance = json.loads((args.release / "release.json").read_text())["episodes"][0][
        "provenance"
    ]
    roots = {
        "codex": ROOT / "controller-all-codex",
        "openvla": ROOT / "controller-all-live",
    }
    protocol = json.loads((roots["codex"] / "protocol.json").read_text())
    assert protocol == json.loads((roots["openvla"] / "protocol.json").read_text())
    scores = {
        model: {
            row["episode"]: row
            for row in json.loads((root / "scores.json").read_text())
        }
        for model, root in roots.items()
    }
    clips = args.output / "clips"
    clips.mkdir()
    entries = []
    for trial in protocol:
        episode = trial["episode"]
        lanes = [
            Lane.read(model, root / episode, scores[model][episode], provenance)
            for model, root in roots.items()
        ]
        name = f"{trial['task']}-{trial['seed']}"
        clip = clips / f"{name}.mp4"
        count = encode_views(
            lanes, graph, trial, clip, ("Codex", "OpenVLA-Mini"), (0, 1)
        )
        entries.append((clip, name.replace("_", " "), count))
        print(name, count, flush=True)
    join_chapters(entries, args.output / "matched-starts.mp4")


if __name__ == "__main__":
    main()
