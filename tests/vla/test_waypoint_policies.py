"""Exercise waypoint workers, provider transports and inference timeouts offline."""

import argparse
import base64
import io
import json
import os
import time
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from drone_vla.policy_worker import PolicyWorker
from drone_vla.waypoint_execution import Snapshot
from drone_vla.waypoint_policy import (
    COLUMNS,
    HORIZON_KEYS,
    gpt_prediction,
    policy_arguments,
)


def test_responses_request_uses_actual_camera_rgb_and_metric_rows(
    tmp_path: Path,
) -> None:
    png = tmp_path / "frame.png"
    Image.new("RGB", (224, 224), (31, 59, 82)).save(png)
    rows = {
        key: dict(zip(COLUMNS, [0.1 * i, 0.0, 0.0, 0.01], strict=True))
        for i, key in enumerate(HORIZON_KEYS)
    }
    payload = {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": json.dumps(rows)}],
            }
        ],
    }
    with (
        patch.dict("os.environ", OPENAI_API_KEY="offline-fixture"),
        patch(
            "urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(payload).encode()),
        ) as transport,
    ):
        result = gpt_prediction(
            {"instruction": "pass the gate", "pose": [0, 0, 1, 1, 0, 0, 0]},
            png,
            {"objects": [], "portals": [], "relations": []},
            "offline",
            1.0,
        )
    body = json.loads(transport.call_args.args[0].data)
    assert body["text"]["format"]["strict"] and list(
        body["text"]["format"]["schema"]["properties"]
    ) == list(HORIZON_KEYS)
    url = body["input"][0]["content"][1]["image_url"]
    assert base64.b64decode(url.split(",")[1]) == png.read_bytes()
    np.testing.assert_allclose(result[:, 0], [0, 0.1, 0.2])


def test_resident_recorded_worker_writes_matching_episode_and_pixels(
    tmp_path: Path,
) -> None:
    parser = argparse.ArgumentParser()
    policy_arguments(parser)
    args = parser.parse_args(["--delay", "0"])
    recording = json.loads(args.recording.read_text())
    start = np.array(recording["world_xyz_yaw"][0])
    pose = np.r_[start[:3], np.roll(Rotation.from_euler("z", start[3]).as_quat(), 1)]
    folder = tmp_path / "worker"
    with PolicyWorker.start(args, folder) as worker:
        rgb = np.full((360, 640, 3), [12, 90, 30], dtype=np.uint8)
        worker.submit(Snapshot("test", 0, 10.0, pose), rgb, "fly", 0.0)
        until = time.monotonic() + 5
        reply = worker.poll(0)
        while reply is None and time.monotonic() < until:
            time.sleep(0.005)
            reply = worker.poll(0)
        assert reply and (reply["episode"], reply["index"]) == ("test", 0)
        world = start[:3] + Rotation.from_euler("z", start[3]).apply(
            np.array(reply["rows"])[:, :3]
        )
        np.testing.assert_allclose(world, np.array(recording["world_xyz_yaw"])[1:4, :3])
        image = cv2.imread(str(folder / "000000.png"))
        assert image.shape == (224, 224, 3) and image[0, 0].tolist() == [30, 90, 12]


@pytest.mark.parametrize(
    "prompt_style", ["baseline", "settle", "calibrated", "gate-history"]
)
def test_codex_worker_reads_cli_final_message_for_each_exposure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prompt_style: str
) -> None:
    # The CLI boundary is a process. Exercise its stdin and file arguments
    # through a resident worker without consuming subscription usage in CI.
    cli = tmp_path / "codex"
    cli.write_text(
        """#!/bin/sh
set -eu
if [ "$1" = login ]; then
    echo 'Logged in using ChatGPT' >&2
    exit 0
fi
test "$1" = exec
test -z "${OPENAI_API_KEY:-}${CODEX_API_KEY:-}${CODEX_CI_API_KEY:-}"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --image) shift; image=$1 ;;
        --output-schema) shift; schema=$1 ;;
        --output-last-message) shift; answer=$1 ;;
        --model) shift; test "$1" = test-codex ;;
    esac
    shift
done
cat > "$image.prompt"
cp "$schema" "$image.schema"
if [ -f "$image.rows" ]; then
    cp "$image.rows" "$answer"
else
    exit 7
fi
echo 'diagnostic text, not the prediction'
"""
    )
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_CI_API_KEY"):
        monkeypatch.setenv(name, "offline-test")
    parser = argparse.ArgumentParser()
    policy_arguments(parser)
    release = tmp_path / "release"
    release.mkdir()
    graph = b'{"objects": [], "portals": [], "relations": []}'
    (release / "map.json").write_bytes(graph)
    (release / "release.json").write_text(
        json.dumps(
            {
                "scene_graph": "map.json",
                "files": {"map.json": sha256(graph).hexdigest()},
                "world_frame": "nighttime_net_world",
                "horizons_s": [0.5, 1.0, 1.5],
            }
        )
    )
    args = parser.parse_args(
        [
            "--backend",
            "codex",
            "--model",
            "test-codex",
            "--release",
            str(release),
            "--codex-prompt",
            prompt_style,
        ]
    )
    folder = tmp_path / "mailbox"
    pose = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    rgb = np.full((224, 224, 3), [12, 91, 30], dtype=np.uint8)
    with PolicyWorker.start(args, folder) as worker:
        (folder / "000000.png.rows").write_text(
            json.dumps(
                {
                    key: dict(zip(COLUMNS, [0.1 * i, 0, 0, 0], strict=True))
                    for i, key in enumerate(HORIZON_KEYS)
                }
            )
        )
        for index, episode in enumerate(("cli", "cli", "new-flight")):
            worker.submit(
                Snapshot(episode, index, 1.0 + index, pose),
                rgb,
                "Hold near the gate",
                0.0,
            )
            deadline = time.monotonic() + 5
            while (reply := worker.poll(index)) is None:
                assert time.monotonic() < deadline
                time.sleep(0.005)
            assert (reply["episode"], reply["index"]) == (episode, index)
            if index == 0:
                np.testing.assert_allclose(np.array(reply["rows"])[:, 0], [0, 0.1, 0.2])
            else:
                assert "error" in reply and "rows" not in reply
    schema = json.loads((folder / "000000.png.schema").read_text())
    assert schema["required"] == list(HORIZON_KEYS)
    text = (folder / "000000.png.prompt").read_text()
    assert ("return three zero offsets" in text) == (prompt_style != "baseline")
    assert ("1.10 m" in text) == (prompt_style in {"calibrated", "gate-history"})
    prompt = json.loads(text.splitlines()[-1])
    if prompt_style == "gate-history":
        for index, positions in enumerate(([], [pose[:3].tolist()], [])):
            sent = (folder / f"{index:06}.png.prompt").read_text()
            mission = json.loads(sent.splitlines()[-1])["mission"]
            assert f"in time order: {json.dumps(positions)}." in mission
        prompt["mission"] = prompt["mission"].splitlines()[0]
    assert prompt == {
        "mission": "Hold near the gate",
        "pose": pose.tolist(),
        "map": json.loads(graph),
    }


def test_pause_timeout_holds_the_last_reference_and_discards_late_reply(
    tmp_path: Path,
) -> None:
    from drone_vla.inference_schedule import InferenceSchedule
    from drone_vla.trajectory_validation import Geometry
    from drone_vla.waypoint_execution import Executor

    parser = argparse.ArgumentParser()
    policy_arguments(parser)
    args = parser.parse_args(["--delay", "0.08", "--timeout", "0.03"])
    pose = np.array([0, 0, 1, 1, 0, 0, 0])
    flight = Executor(
        np.array([0, 0, 1, 0]),
        Geometry(
            {"boxes": [], "lower": [-2, -2, 0], "upper": [2, 2, 2], "apertures": []}
        ),
        0.05,
    )

    def capture() -> np.ndarray:
        return np.zeros((224, 224, 3), dtype=np.uint8)

    with PolicyWorker.start(args, tmp_path / "worker") as worker:
        schedule = InferenceSchedule(
            flight, worker, "timeout", "fly", "pause", args.timeout, 1.5
        )
        assert schedule.tick(1.0, pose, 0.0, capture) == ""
        assert schedule.events[0]["stamp"] == schedule.events[0]["capture"] == 1.0
        assert schedule.events[0]["status"] == "inference timeout"
        deadline = time.monotonic() + 5
        while worker.poll(0) is None:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert schedule.tick(1.5, pose, 0.0, capture) == ""
        assert schedule.tick(2.0, pose, 0.0, capture) == "inference timeout"
        assert flight.pending is None and schedule.index == 1
        np.testing.assert_array_equal(flight.sample(2.0).pose, [0, 0, 1, 0])
