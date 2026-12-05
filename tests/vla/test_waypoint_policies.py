"""Check the GPT wire contract offline and the real worker process on a recorded pose."""

import argparse
import base64
import io
import json
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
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
