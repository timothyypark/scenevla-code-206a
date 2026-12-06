"""Real USD → route → recorder/inspector integration, independent of Kit."""

import copy
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from drone_vla.gates import Layout
from drone_vla.synthetic import generate
from drone_vla.synthetic_recording import (
    Recording,
    calibration,
    complete_episode,
    digest,
    inspect_episode,
    validate_annotations,
)
from drone_vla.trajectory import Task, Trajectory, compile_trajectory, dump_json
from drone_vla.trajectory_preview import preview

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def task() -> Task:
    return Task.read(ROOT / "configs/vla/tasks/lower_then_upper.yaml")


@pytest.mark.parametrize("filename", ["lower_then_upper.yaml", "reverse_revisit.yaml"])
def test_real_geometry_motion_and_order(filename: str) -> None:
    task = Task.read(ROOT / "configs/vla/tasks" / filename)
    tr, meta = compile_trajectory(task, 0, 0)
    times = np.arange(round(tr.duration * 120) + 1) / 120
    state = tr.sample(times)
    expected = [s for s in task.data["steps"] if s["type"] == "gate"]
    events = task.geometry.score(state["position"], times, expected, task.radius)
    assert [e["step_id"] for e in events] == [s["id"] for s in expected]
    for event, reference in zip(events, meta["events"], strict=True):
        assert abs(event["t_sim"] - reference["t_sim"]) < 1e-4
        assert 0 <= event["exit_t_sim"] - reference["exit_t_sim"] < 1 / 120
    for key, limit in (
        ("velocity_world", 0.8),
        ("acceleration_world", 1.0),
        ("angular_velocity_rig", np.deg2rad(45)),
        ("angular_acceleration_rig", np.deg2rad(90)),
    ):
        assert np.linalg.norm(state[key], axis=1).max() <= limit + 1e-8
        np.testing.assert_allclose(state[key][[0, -1]], 0, atol=1e-9)
    # Numerical derivatives independently check the analytic translation and rotation.
    np.testing.assert_allclose(
        np.gradient(state["velocity_world"], 1 / 120, axis=0),
        state["acceleration_world"],
        atol=0.006,
    )
    assert (
        np.max(
            np.linalg.norm(
                np.gradient(state["acceleration_world"], 1 / 120, axis=0), axis=1
            )
        )
        <= 3.01
    )
    from scipy.spatial.transform import Rotation

    rotations = Rotation.from_quat(np.roll(state["orientation_wxyz"], -1, axis=1))
    rates = (rotations[:-1].inv() * rotations[1:]).as_rotvec() * 120
    np.testing.assert_allclose(
        rates,
        (state["angular_velocity_rig"][:-1] + state["angular_velocity_rig"][1:]) / 2,
        atol=0.001,
    )


def test_reproducible_varied_paths_and_artifacts(task: Task, tmp_path: Path) -> None:
    first, _ = compile_trajectory(task, 2, 0)
    second, _ = compile_trajectory(task, 2, 0)
    other, _ = compile_trajectory(task, 3, 0)
    np.testing.assert_array_equal(first.points, second.points)
    np.testing.assert_array_equal(first.angles, second.angles)
    assert not np.array_equal(first.points, other.points)
    first.save(tmp_path / "trajectory.npz")
    second.save(tmp_path / "repeat.npz")
    assert digest(tmp_path / "trajectory.npz") == digest(tmp_path / "repeat.npz")
    restored = Trajectory.read(tmp_path / "trajectory.npz")
    np.testing.assert_array_equal(
        first.sample(np.array([0.1, 1.0]))["position"],
        restored.sample(np.array([0.1, 1.0]))["position"],
    )


def test_stable_numbers_and_disabled_gate_references(
    task: Task, tmp_path: Path
) -> None:
    assert task.scene.gates is not None
    layout = task.scene.gates
    data = copy.deepcopy(layout.data)
    data["asset_root"] = str((layout.path.parent / data["asset_root"]).resolve())
    data["gates"].reverse()
    data["gates"][0]["enabled"] = False
    path = tmp_path / "layout.yaml"
    path.write_text(yaml.safe_dump(data))
    parsed = Layout.read(path)
    assert [(g.id, g.number, g.enabled) for g in parsed.gates] == [
        ("stacked_02", 2, False),
        ("stacked_01", 1, True),
    ]
    data["gates"][0]["number"] = 1
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(AssertionError, match="duplicate gate number"):
        Layout.read(path)


def test_collision_wrong_order_and_coarse_crossings(task: Task) -> None:
    geo = task.geometry
    for box in geo.data["boxes"]:
        center = np.asarray(box["center"])
        assert not geo.clear(center, center, task.radius)
    assert not geo.clear(np.array([10.0, 0, 1]), np.array([0.0, 0.0, 1]), task.radius)
    tr, meta = compile_trajectory(task, 0, 0)
    expected = [s for s in task.data["steps"] if s["type"] == "gate"]
    with pytest.raises(AssertionError, match="unexpected_crossing"):
        geo.score(
            tr.points,
            np.r_[0, np.cumsum(tr.durations)],
            list(reversed(expected)),
            task.radius,
        )
    events = geo.score(
        tr.points, np.r_[0, np.cumsum(tr.durations)], expected, task.radius
    )
    assert len(events) == len(meta["events"])
    # Keep a completed first passage available when a sequence ends early.
    times = np.r_[0, np.cumsum(tr.durations)]
    first_leg = times <= events[0]["exit_t_sim"]
    partial = geo.passages(
        tr.points[first_leg], times[first_leg], expected, task.radius
    )
    assert next(partial) == events[0]
    with pytest.raises(AssertionError, match="incomplete crossings"):
        next(partial)
    # A tangent segment in the gate plane is not a crossing.
    a = geo.data["apertures"][0]
    c = np.asarray(a["center"])
    r = np.asarray(a["rotation"])
    assert not geo.crossings(c - r[:, 0] * 0.1, c + r[:, 0] * 0.1)


def test_invalid_reference_and_start_inside_opening(task: Task, tmp_path: Path) -> None:
    assert task.scene.gates is not None
    config = copy.deepcopy(task.data)
    config.update(scene=str(task.scene.path), gate_layout=str(task.scene.gates.path))
    config["steps"][0]["gate"] = 999
    path = tmp_path / "unknown.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(AssertionError, match="Unknown/disabled opening"):
        Task.read(path)
    config = copy.deepcopy(task.data)
    config["start"]["position_m"] = task.geometry.data["apertures"][0]["center"]
    config["variation"]["start_xy_radius_m"] = 0
    with pytest.raises(AssertionError, match="start inside passage slab"):
        compile_trajectory(replace(task, data=config), 0, 0)


def test_generation_preview_and_finite_failure_report(
    task: Task, tmp_path: Path
) -> None:
    assert task.scene.gates is not None
    config = copy.deepcopy(task.data)
    config.update(scene=str(task.scene.path), gate_layout=str(task.scene.gates.path))
    config["variation"].update(episodes=2, max_attempts_per_episode=2)
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(config))
    result = generate(path, tmp_path / "batch")
    assert len(result["episodes"]) == 2 and not result["failures"]
    html = preview(tmp_path / "batch").read_text()
    assert "<canvas" in html and "stacked_01" in html and "<script src=" not in html
    config["start"]["position_m"] = [100, 0, 1]
    path.write_text(yaml.safe_dump(config))
    result = generate(path, tmp_path / "failed")
    assert len(result["failures"]) == 2 and not result["episodes"]
    assert len((tmp_path / "failed/attempts.jsonl").read_text().splitlines()) == 4


def test_recording_backpressure_integrity_and_annotation(
    task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cv2

    tr = Trajectory(
        np.array([[0.0, 0.0, 0.45], [0.1, 0.0, 0.45], [0.1, 0.0, 0.45]]),
        np.zeros((3, 2)),
        np.array([2.0, 8.0]),
        np.array([0, 1]),
    )
    folder = tmp_path / "episode"
    folder.mkdir()
    tr.save(folder / "trajectory.npz")
    config = copy.deepcopy(task.data)
    config["steps"] = [
        {"id": "move", "type": "waypoint", "position_m": [0.1, 0, 0.45]},
        {"id": "stop", "type": "hold", "duration_s": 8.0},
    ]
    config["camera"]["resolution"] = [64, 36]
    manifest = {
        "schema": "synthetic_camera_episode_v1",
        "episode_uuid": "integration-test",
        "task": config,
        "camera": calibration(config["camera"]),
        "geometry": task.geometry.data,
        "radius_m": task.radius,
        "trajectory_sha256": digest(folder / "trajectory.npz"),
    }
    original = cv2.imwrite

    def slow_write(filename: str, image: np.ndarray) -> bool:
        time.sleep(0.003)
        return original(filename, image)

    monkeypatch.setattr(cv2, "imwrite", slow_write)
    recorder = Recording(folder, manifest)
    ticks = np.arange(1201)
    data = tr.sample(ticks / 120)
    for i, tick in enumerate(ticks):
        sample = {k: v[i].copy() for k, v in data.items()}
        sample.update(tick=int(tick), t_wall=time.monotonic(), completed_passages=0)
        recorder.sample(sample)
        if tick % 8 == 0:
            frame = int(tick // 8)
            recorder.enqueue(
                np.full((36, 64, 3), frame % 255, dtype=np.uint8),
                {
                    "frame_id": frame,
                    "tick": int(tick),
                    "t_sim": float(tick / 120),
                    "T_world_camera_optical": sample["T_world_camera_optical"].tolist(),
                    "capture_duration_s": 0.001,
                    "t_wall": time.monotonic(),
                    "image": f"images/{frame:08d}.png",
                },
            )
    summary = recorder.close("success")
    assert summary["dropped_frames"] == 0 and summary["queue_peak"] == 8
    assert len(recorder.chunks) == 2
    assert complete_episode(folder)["valid"]
    assert inspect_episode(folder)["frames"] == 151
    labels = tmp_path / "labels.json"
    dump_json(
        labels,
        {
            "schema": "synthetic_annotations_v1",
            "episode_uuid": "integration-test",
            "annotator": "tester",
            "revision": 1,
            "segments": [
                {"start_tick": 0, "end_tick": 100, "instruction": "Move right"}
            ],
        },
    )
    validate_annotations(labels, manifest, 1200)
    assert inspect_episode(folder)["valid"]
    for name in ("images/00000000.png", "state/000000.npz", "frames.jsonl"):
        path = folder / name
        original_bytes = path.read_bytes()
        path.write_bytes(b"corrupted")
        with pytest.raises(AssertionError, match="integrity mismatch"):
            inspect_episode(folder)
        path.write_bytes(original_bytes)
    altered = json.loads((folder / "manifest.json").read_text())
    altered["camera"]["intrinsics"][0] *= 2
    dump_json(folder / "manifest.json", altered)
    with pytest.raises(AssertionError, match="Calibration differs"):
        inspect_episode(folder, False)


def test_real_writer_failure_terminates_without_completion(tmp_path: Path) -> None:
    recorder = Recording(tmp_path, {})
    (tmp_path / "images").rmdir()
    recorder.enqueue(np.zeros((8, 8, 3), np.uint8), {"image": "images/00000000.png"})
    summary = recorder.close("recording_error")
    assert summary["recording_error"] and not recorder.worker.is_alive()
    assert not (tmp_path / "complete.json").exists()
