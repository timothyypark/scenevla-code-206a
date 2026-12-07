"""Build paired display videos from saved model inputs, using their simulation timestamps."""

import argparse
import json
import subprocess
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
WIDTH, HEIGHT = 1120, 472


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


def encode_pair(lanes: list[Lane], graph: dict, trial: dict, output: Path) -> int:
    chart = ReplayMap(graph, [lane.track for lane in lanes], 222, 184)
    base = np.full((HEIGHT, WIDTH, 3), (33, 27, 21), np.uint8)
    for j, line in enumerate(textwrap.wrap(trial["instruction"], width=80)):
        label(base, line, (14, 25 + 24 * j), 0.61)
    label(base, f"Seed {trial['seed']}", (WIDTH - 178, 22), 0.52)
    for n, display in enumerate(("Codex", "OpenVLA-Mini")):
        label(base, display, (14 + n * 560, 84), 0.72)
    cv2.line(base, (560, 61), (560, HEIGHT - 1), (87, 80, 73), 1)
    # Play the union of both request clocks. Even tightly spaced rejected plans
    # get a full video frame. A lane holds its last real observation between requests.
    clock = np.unique(np.concatenate([np.r_[lane.ticks, lane.end] for lane in lanes]))
    last = [-1, -1]
    cached = [base[:, :560].copy(), base[:, 560:].copy()]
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
        f"{WIDTH}x{HEIGHT}",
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
                for n, lane in enumerate(lanes):
                    k = int(lane.ticks.searchsorted(tick, side="right")) - 1
                    if k >= 0 and k != last[n]:
                        panel = base[:, n * 560 : (n + 1) * 560].copy()
                        image = cv2.imread(str(lane.images[k]))
                        assert image is not None and image.shape == (224, 224, 3)
                        panel[100:452, 12:364] = cv2.resize(
                            image, (352, 352), interpolation=cv2.INTER_LINEAR
                        )
                        stamp = lane.ticks[k] / SIM_HZ
                        panel[154:338, 327:549] = chart.frame(n, stamp)
                        label(panel, f"Camera  {stamp:.2f} s", (372, 131), 0.48)
                        cached[n], last[n] = panel, k
                    x = n * 560
                    frame[60:, x : x + 560] = cached[n][60:]
                    if tick >= lane.end:
                        label(frame, lane.outcome, (x + 370, 372), 0.46)
                        label(
                            frame,
                            f"Ended  {lane.end / SIM_HZ:.2f} s",
                            (x + 370, 401),
                            0.43,
                        )
                label(frame, f"Sim  {tick / SIM_HZ:.2f} s", (WIDTH - 178, 48), 0.55)
                duration = (
                    FPS
                    if j + 1 == len(clock)
                    else max(1, round((clock[j + 1] - tick) * FPS / (8 * SIM_HZ)))
                )
                pixels = frame.tobytes()
                for _ in range(duration):
                    pipe.write(pixels)
                count += duration
        assert encoder.wait() == 0
    return count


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
    listing = []
    chapters = [";FFMETADATA1"]
    start = 0
    for trial in protocol:
        episode = trial["episode"]
        lanes = [
            Lane.read(model, root / episode, scores[model][episode], provenance)
            for model, root in roots.items()
        ]
        name = f"{trial['task']}-{trial['seed']}"
        clip = clips / f"{name}.mp4"
        count = encode_pair(lanes, graph, trial, clip)
        listing.append(f"file 'clips/{clip.name}'")
        chapters.extend(
            [
                "[CHAPTER]",
                f"TIMEBASE=1/{FPS}",
                f"START={start}",
                f"END={start + count}",
                f"title={trial['task'].replace('_', ' ')} - seed {trial['seed']}",
            ]
        )
        start += count
        print(name, count, flush=True)
    paths = args.output / "clips.ffconcat"
    paths.write_text("\n".join(listing) + "\n")
    metadata = args.output / "chapters.txt"
    metadata.write_text("\n".join(chapters) + "\n")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-i",
            str(paths),
            "-i",
            str(metadata),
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
            str(args.output / "matched-starts.mp4"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
