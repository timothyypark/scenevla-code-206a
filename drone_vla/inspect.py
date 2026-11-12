"""Validate a recorded flight and plot its trajectory alongside sampled RGB."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def validate(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("schema") == "synthetic_camera_episode_v1":
        from drone_vla.synthetic_recording import inspect_episode

        return inspect_episode(folder)
    data = np.load(folder / "telemetry.npz")
    summary = json.loads((folder / "summary.json").read_text())
    assert not summary["recording_error"], summary
    stamps = data["t_sim"]
    assert len(stamps) >= 2 and np.all(np.diff(stamps) > 0)
    assert np.all(np.diff(data["t_wall"]) > 0)
    assert all(np.isfinite(data[key]).all() for key in data.files)
    assert np.allclose(np.linalg.norm(data["orientation_wxyz"], axis=1), 1)
    frames = [
        json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()
    ]
    assert frames and len(frames) == summary["frames"]
    ids = [frame["frame_id"] for frame in frames]
    assert len(set(ids)) == len(ids) and np.all(np.diff(ids) > 0)
    frame_stamps = np.array([frame["t_sim"] for frame in frames])
    assert np.all(np.diff(frame_stamps) > 0)
    mount = np.array(manifest["T_body_camera_optical"])
    for frame in frames:
        assert (folder / frame["image"]).is_file()
        index = int(np.argmin(abs(stamps - frame["t_sim"])))
        assert abs(stamps[index] - frame["t_sim"]) < 1e-8, (
            "Frame lacks a matching physical state"
        )
        body = np.eye(4)
        body[:3, 3] = data["position"][index]
        body[:3, :3] = Rotation.from_quat(
            np.roll(data["orientation_wxyz"][index], -1)
        ).as_matrix()
        frame_mount = np.array(frame.get("T_body_camera_optical", mount))
        assert np.allclose(
            body @ frame_mount, frame["T_world_camera_optical"], atol=1e-3
        )
        if "camera" in frame:
            camera = frame["camera"]
            assert len(camera["intrinsics"]) == 4 and all(
                np.isfinite(camera["intrinsics"])
            )
            assert camera["intrinsics"][0] > 0 and camera["intrinsics"][1] > 0
    wall = np.array([frame["t_wall"] for frame in frames])
    assert np.all(np.diff(wall) > 0)
    capture = np.array([frame["capture_duration_s"] for frame in frames])
    return {
        "valid": True,
        "samples": len(stamps),
        "frames": len(frames),
        "outcome": summary["outcome"],
        "capture_p95_ms": float(np.percentile(capture, 95) * 1000),
        "observed_fps": float(1 / np.mean(np.diff(wall))) if len(wall) > 1 else 0,
        "real_time_factor": float(
            (stamps[-1] - stamps[0]) / (data["t_wall"][-1] - data["t_wall"][0])
        ),
        "latency_scope": "capture duration only; display latency not measured",
    }


def plot(folder: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.load(folder / "telemetry.npz")
    frames = [
        json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()
    ]
    events = [
        json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()
    ]
    fig = plt.figure(figsize=(14, 7), layout="constrained")
    grid = fig.add_gridspec(3, 2)
    trajectory = fig.add_subplot(grid[:, 0], projection="3d")
    trajectory.plot(*data["position"].T)
    trajectory.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title=folder.name)
    for event in events:
        index = np.argmin(abs(data["t_sim"] - event["t_sim"]))
        p = data["position"][index]
        trajectory.scatter(*p)
        trajectory.text(*p, event["event"])
    for row, index in enumerate(np.linspace(0, len(frames) - 1, 3, dtype=int)):
        frame = frames[index]
        ax = fig.add_subplot(grid[row, 1])
        ax.imshow(plt.imread(folder / frame["image"]))
        ax.set_title(f"Frame {frame['frame_id']} — simulation {frame['t_sim']:.3f} s")
        ax.axis("off")
    fig.savefig(folder / "inspection.png", dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    args = parser.parse_args()
    result = validate(args.episode)
    (args.episode / "validation.json").write_text(json.dumps(result, indent=2))
    if (args.episode / "telemetry.npz").exists():
        plot(args.episode)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
