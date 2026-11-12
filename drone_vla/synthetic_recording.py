"""Chunked synthetic truth recordings, integrity validation and manual annotations."""

import json
import time
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from drone_vla.recording import ImageWriter
from drone_vla.trajectory import OPTICAL_TO_RIG, Trajectory, dump_json
from drone_vla.trajectory_validation import Geometry


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        h = sha256()
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class Recording(ImageWriter):
    def __init__(self, folder: Path, manifest: dict[str, Any]) -> None:
        (folder / "images").mkdir()
        (folder / "state").mkdir()
        dump_json(folder / "manifest.json", manifest)
        self.chunks: list[dict[str, Any]] = []
        self.samples: list[dict[str, Any]] = []
        self.started = time.monotonic()
        super().__init__(folder)

    def sample(self, sample: dict[str, Any]) -> None:
        self.samples.append(sample)
        if len(self.samples) >= 1024:
            self.flush_states()

    def flush_states(self) -> None:
        if not self.samples:
            return
        path = self.folder / "state" / f"{len(self.chunks):06d}.npz"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                **{
                    k: np.asarray([s[k] for s in self.samples]) for k in self.samples[0]
                },
            )
        temporary.replace(path)
        self.chunks.append(
            {
                "path": str(path.relative_to(self.folder)),
                "samples": len(self.samples),
                "sha256": digest(path),
            }
        )
        self.samples.clear()
        dump_json(self.folder / "state/index.json", self.chunks)

    def close(self, outcome: str) -> dict[str, Any]:
        self.finish_images()
        self.flush_states()
        summary = {
            "outcome": outcome,
            "recording_error": self.error,
            "frames": self.written,
            "samples": sum(c["samples"] for c in self.chunks),
            "dropped_frames": self.dropped,
            "queue_peak": self.queue_peak,
            "wall_seconds": time.monotonic() - self.started,
        }
        dump_json(self.folder / "summary.json", summary)
        return summary


def states(folder: Path) -> dict[str, np.ndarray]:
    chunks: dict[str, list[np.ndarray]] = {}
    for item in json.loads((folder / "state/index.json").read_text()):
        path = folder / item["path"]
        assert digest(path) == item["sha256"], f"corrupt state chunk {path}"
        with np.load(path, allow_pickle=False) as data:
            assert len(data["tick"]) == item["samples"]
            for key in data.files:
                chunks.setdefault(key, []).append(data[key].copy())
    return {k: np.concatenate(v) for k, v in chunks.items()}


def validate_annotations(path: Path, manifest: dict[str, Any], last_tick: int) -> None:
    d = json.loads(path.read_text())
    assert (
        d["schema"] == "synthetic_annotations_v1"
        and d["episode_uuid"] == manifest["episode_uuid"]
    )
    assert (
        isinstance(d["annotator"], str)
        and type(d["revision"]) is int
        and d["revision"] > 0
    )
    for segment in d["segments"]:
        assert type(segment["start_tick"]) is int and type(segment["end_tick"]) is int
        assert 0 <= segment["start_tick"] <= segment["end_tick"] <= last_tick
        assert (
            isinstance(segment["instruction"], str) and segment["instruction"].strip()
        )


def inspect_episode(folder: Path, verify_integrity: bool = True) -> dict[str, Any]:
    import cv2

    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["schema"] == "synthetic_camera_episode_v1"
    if verify_integrity:
        complete = json.loads((folder / "complete.json").read_text())
        assert complete["integrity_sha256"] == digest(folder / "integrity.json")
        inventory = json.loads((folder / "integrity.json").read_text())
        for name, item in inventory.items():
            path = folder / name
            assert (
                path.stat().st_size == item["bytes"] and digest(path) == item["sha256"]
            ), f"integrity mismatch: {name}"
    summary = json.loads((folder / "summary.json").read_text())
    assert not summary["recording_error"] and summary["dropped_frames"] == 0
    data = states(folder)
    assert all(np.isfinite(v).all() for v in data.values())
    camera = manifest["camera"]
    expected_camera = calibration(manifest["task"]["camera"])
    assert camera == expected_camera, "Calibration differs from task"
    trajectory = Trajectory.read(folder / "trajectory.npz")
    assert digest(folder / "trajectory.npz") == manifest["trajectory_sha256"]
    count = round(trajectory.duration * camera["state_hz"]) + 1
    assert (
        np.array_equal(data["tick"], np.arange(count)) and summary["samples"] == count
    )
    times = data["tick"] / camera["state_hz"]
    np.testing.assert_allclose(data["t_sim"], times, rtol=0, atol=1e-10)
    assert np.all(np.diff(data["t_wall"]) > 0)
    actual = trajectory.sample(times)
    for key in actual:
        np.testing.assert_allclose(
            data[key], actual[key], rtol=1e-6, atol=1e-6, err_msg=key
        )
    motion = manifest["task"]["motion"]
    peak_jerk = (
        60
        * np.linalg.norm(np.diff(trajectory.points, axis=0), axis=1)
        / trajectory.durations**3
    )
    assert np.max(peak_jerk) <= motion["max_jerk_m_s3"] + 1e-6
    for key, limit in (
        ("velocity_world", motion["max_speed_m_s"]),
        ("acceleration_world", motion["max_acceleration_m_s2"]),
        ("angular_velocity_rig", np.deg2rad(motion["max_angular_speed_deg_s"])),
        (
            "angular_acceleration_rig",
            np.deg2rad(motion["max_angular_acceleration_deg_s2"]),
        ),
    ):
        assert np.max(np.linalg.norm(data[key], axis=1)) <= limit + 1e-6, key
    np.testing.assert_allclose(
        np.linalg.norm(data["orientation_wxyz"], axis=1), 1, atol=1e-6
    )
    for key in (
        "velocity_world",
        "acceleration_world",
        "angular_velocity_rig",
        "angular_acceleration_rig",
    ):
        assert np.max(np.abs(data[key][-1])) < 1e-6, f"nonstationary finish: {key}"
    expected = [s for s in manifest["task"]["steps"] if s["type"] == "gate"]
    events = Geometry(manifest["geometry"]).score(
        data["position"], times, expected, manifest["radius_m"]
    )
    completed = np.zeros(count, dtype=int)
    for event in events:
        completed += times >= event["exit_t_sim"] - 1e-10
    assert np.array_equal(data["completed_passages"], completed)
    assert all(np.isfinite(camera["intrinsics"])) and camera["intrinsics"][0] > 0
    frames = [
        json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()
    ]
    stride = camera["state_hz"] // camera["capture_hz"]
    assert [f["tick"] for f in frames] == list(range(0, count, stride))
    assert [f["frame_id"] for f in frames] == list(range(len(frames)))
    assert np.all(np.diff([f["t_wall"] for f in frames]) > 0)
    assert len(frames) == summary["frames"]
    for frame in frames:
        tick = frame["tick"]
        assert frame["image"] == f"images/{frame['frame_id']:08d}.png"
        assert abs(frame["t_sim"] - times[tick]) < 1e-10
        np.testing.assert_allclose(
            frame["T_world_camera_optical"],
            data["T_world_camera_optical"][tick],
            atol=1e-3,
            rtol=0,
        )
        pixels = cv2.imread(str(folder / frame["image"]))
        assert (
            pixels is not None and list(pixels.shape[:2][::-1]) == camera["resolution"]
        )
    outcome = "success" if len(events) == len(expected) else "incomplete"
    assert outcome == summary["outcome"]
    result = {
        "valid": True,
        "outcome": outcome,
        "frames": len(frames),
        "samples": count,
        "duration_s": trajectory.duration,
        "real_time_factor": trajectory.duration / summary["wall_seconds"],
        "crossings": events,
        "capture_p50_p95_ms": (
            1000 * np.percentile([f["capture_duration_s"] for f in frames], [50, 95])
        ).tolist(),
        "encode_p50_p95_ms": (
            1000 * np.percentile([f["encode_write_s"] for f in frames], [50, 95])
        ).tolist(),
        "bytes": sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
    }
    dump_json(folder / "validation.json", result)
    return result


def complete_episode(folder: Path) -> dict[str, Any]:
    result = inspect_episode(folder, False)
    events = [{"event": "passage", **event} for event in result["crossings"]]
    events.append(
        {
            "event": "episode_end",
            "t_sim": result["duration_s"],
            "outcome": result["outcome"],
        }
    )
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    inventory = {
        str(p.relative_to(folder)): {"bytes": p.stat().st_size, "sha256": digest(p)}
        for p in sorted(folder.rglob("*"))
        if p.is_file()
        and p.name not in ("integrity.json", "complete.json", "validation.json")
    }
    dump_json(folder / "integrity.json", inventory)
    dump_json(
        folder / "complete.json",
        {
            "valid": True,
            "outcome": result["outcome"],
            "integrity_sha256": digest(folder / "integrity.json"),
        },
    )
    return result


def calibration(settings: dict[str, Any]) -> dict[str, Any]:
    import math

    width, height = settings["resolution"]
    focal = width / (2 * math.tan(math.radians(settings["hfov_deg"]) / 2))
    mount = np.eye(4)
    mount[:3, :3] = OPTICAL_TO_RIG
    return {
        **settings,
        "intrinsics": [focal, focal, width / 2, height / 2],
        "distortion": [0.0, 0.0, 0.0, 0.0],
        "T_rig_camera_optical": mount.tolist(),
        "clipping_m": [0.03, 200.0],
        "scope": "synthetic rectified pinhole, co-located rig and optical centers; not hardware calibration",
    }
