"""Actual geometry seed sweep and opt-in multi-episode Isaac qualification."""

import copy
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from drone_vla.synthetic import generate
from drone_vla.synthetic_recording import inspect_episode
from drone_vla.trajectory import Task, compile_trajectory, dump_json

ROOT = Path(__file__).resolve().parents[2]


def test_hundred_seed_actual_scene_sweep(tmp_path: Path) -> None:
    reports = []
    for filename in ("lower_then_upper", "reverse_revisit"):
        task = Task.read(ROOT / f"configs/vla/tasks/{filename}.yaml")
        profiles = []
        rejected = []
        for episode in range(50):
            for attempt in range(task.data["variation"]["max_attempts_per_episode"]):
                try:
                    tr, meta = compile_trajectory(task, episode, attempt)
                except AssertionError as exc:
                    rejected.append(
                        {"episode": episode, "attempt": attempt, "reason": str(exc)}
                    )
                    continue
                sample = tr.sample(np.linspace(0, tr.duration, 1001))
                assert (
                    np.linalg.norm(sample["velocity_world"], axis=1).max() <= 0.8 + 1e-8
                )
                assert (
                    np.linalg.norm(sample["acceleration_world"], axis=1).max()
                    <= 1 + 1e-8
                )
                assert len(meta["events"]) == sum(
                    s["type"] == "gate" for s in task.data["steps"]
                )
                profiles.append(sample["position"])
                break
            else:
                pytest.fail(f"Exhausted attempts: {filename} episode {episode}")
        spread = float(np.std(profiles, axis=0).mean())
        assert spread > 0.01
        reports.append(
            {
                "task": filename,
                "accepted": len(profiles),
                "rejections": rejected,
                "mean_position_std_m": spread,
            }
        )
    dump_json(tmp_path / "seed_sweep.json", reports)


@pytest.mark.skipif(
    os.environ.get("RUN_VLA_GPU") != "1", reason="Requires Isaac GPU rendering"
)
def test_multi_episode_camera_only_collection_and_resume(tmp_path: Path) -> None:
    reports = []
    for filename, sustained in (
        ("lower_then_upper", False),
        ("reverse_revisit", False),
        ("lower_then_upper", True),
    ):
        source = Task.read(ROOT / f"configs/vla/tasks/{filename}.yaml")
        assert source.scene.gates is not None
        config = copy.deepcopy(source.data)
        config.update(
            scene=str(source.scene.path), gate_layout=str(source.scene.gates.path)
        )
        if sustained:
            config["variation"]["episodes"] = 1
            config["steps"][-1]["duration_s"] = 35
        task_path = tmp_path / f"{filename}_{sustained}.yaml"
        task_path.write_text(yaml.safe_dump(config))
        batch = tmp_path / f"{filename}_{sustained}"
        generated = generate(task_path, batch)
        assert not generated["failures"]
        # Real interrupted-output recovery: trajectory survives, partial payload is quarantined.
        partial = batch / "episode_000000"
        (partial / "manifest.json").write_text('{"incomplete": true}')
        (partial / "partial.txt").write_text("interrupted before first frame")
        cmd = [
            str(ROOT / "scripts/run_vla_synthetic.sh"),
            "collect",
            "--batch",
            str(batch),
            "--headless",
            "--resume",
        ]
        with (batch / "isaac.log").open("w") as log:
            result = subprocess.run(
                cmd,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
                timeout=600,
                check=False,
            )
        assert result.returncode == 0, (batch / "isaac.log").read_text()
        assert list((batch / "incomplete").glob("*/partial.txt"))
        entries = [
            inspect_episode(batch / entry["folder"]) for entry in generated["episodes"]
        ]
        assert len(entries) == (1 if sustained else 5)
        if sustained:
            assert entries[0]["duration_s"] >= 60
            # Completed resume must validate and leave raw payloads untouched.
            image = partial / "images/00000000.png"
            before = image.stat().st_mtime_ns
            with (batch / "resume.log").open("w") as log:
                result = subprocess.run(
                    cmd,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
                    timeout=240,
                    check=False,
                )
            assert result.returncode == 0 and image.stat().st_mtime_ns == before
        for entry in generated["episodes"]:
            folder = batch / entry["folder"]
            manifest = json.loads((folder / "manifest.json").read_text())
            assert manifest["executor"] == "kinematic_camera"
            assert not (folder / "inputs.jsonl").exists()
        reports.extend(entries)
    dump_json(tmp_path / "qualification.json", reports)
    assert len(reports) == 11 and all(r["valid"] for r in reports)


@pytest.mark.skipif(
    os.environ.get("RUN_VLA_GPU") != "1", reason="Requires Isaac GPU rendering"
)
def test_collection_exit_status_and_stale_completion(tmp_path: Path) -> None:
    source = Task.read(ROOT / "configs/vla/tasks/lower_then_upper.yaml")
    assert source.scene.gates is not None
    config = copy.deepcopy(source.data)
    config.update(
        scene=str(source.scene.path), gate_layout=str(source.scene.gates.path)
    )
    config["steps"] = [{"id": "hold", "type": "hold", "duration_s": 0.2}]
    config["variation"]["episodes"] = 1
    task_path = tmp_path / "task.yaml"
    task_path.write_text(yaml.safe_dump(config))
    batch = tmp_path / "batch"
    assert not generate(task_path, batch)["failures"]
    command = [
        str(ROOT / "scripts/run_vla_synthetic.sh"),
        "collect",
        "--batch",
        str(batch),
        "--headless",
    ]
    for name, suffix, success in (
        ("first", [], True),
        ("refused", [], False),
        ("resume", ["--resume"], True),
    ):
        with (tmp_path / f"{name}.log").open("w") as log:
            result = subprocess.run(
                [*command, *suffix],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
                timeout=240,
                check=False,
            )
        assert (result.returncode == 0) == success, (
            tmp_path / f"{name}.log"
        ).read_text()
    assert inspect_episode(batch / "episode_000000")["valid"]
