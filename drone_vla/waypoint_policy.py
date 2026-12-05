"""Resident model workers. The simulator owns observation IDs and response deadlines."""

import argparse
import base64
import json
import os
import time
import urllib.request
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

COLUMNS = ("forward_m", "left_m", "up_m", "delta_yaw_rad")
HORIZON_KEYS = ("at_0_5_s", "at_1_0_s", "at_1_5_s")


def atomic_json(path: Path, data: object) -> None:
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, allow_nan=False))
    staging.replace(path)


def scene_map(release: Path) -> dict:
    manifest = json.loads((release / "release.json").read_text())
    name = manifest["scene_graph"]
    raw = (release / name).read_bytes()
    assert sha256(raw).hexdigest() == manifest["files"][name]
    assert (
        manifest["horizons_s"] == [0.5, 1.0, 1.5]
        and manifest["world_frame"] == "nighttime_net_world"
    )
    return json.loads(raw)


def recorded_prediction(request: dict, track: np.ndarray, step: float) -> np.ndarray:
    """Replay measured world targets relative to the *current* camera exposure."""
    progress = float(request["replay_s"])
    times = np.arange(len(track)) * step
    future = progress + np.array([0.5, 1.0, 1.5])
    target = np.column_stack([np.interp(future, times, col) for col in track.T])
    pose = np.asarray(request["pose"])
    rot = Rotation.from_quat(np.roll(pose[3:], -1))
    axis = rot.as_matrix()[:, 0]
    yaw = np.arctan2(axis[1], axis[0])
    target[:, :3] = Rotation.from_euler("z", -yaw).apply(target[:, :3] - pose[:3])
    target[:, 3] = np.angle(np.exp(1j * (target[:, 3] - yaw)))
    return target


def gpt_prediction(
    request: dict, image: Path, graph: dict, model: str, timeout: float
) -> np.ndarray:
    row = {
        "type": "object",
        "properties": {k: {"type": "number"} for k in COLUMNS},
        "required": list(COLUMNS),
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": dict.fromkeys(HORIZON_KEYS, row),
        "required": list(HORIZON_KEYS),
        "additionalProperties": False,
    }
    # Match the map fields exposed by the finetuned model's scene description.
    fields = {
        "objects": ("id", "position", "extent", "yaw"),
        "portals": ("id", "object_id", "center", "yaw", "width_m", "height_m"),
        "relations": ("subject", "predicate", "object", "frame"),
    }
    known = {
        group: [{k: item[k] for k in keys} for item in graph[group]]
        for group, keys in fields.items()
    }
    prompt = (
        "Predict three future drone waypoints for this image and mission. Each row is relative "
        "to the position and horizontal heading at image time. Forward, left and up are in "
        "metres, positive yaw turns left in radians. Map and pose share a metric world frame. "
        "Pose is world XYZ followed by world-from-body FLU Hamilton WXYZ.\n"
        + json.dumps(
            {"mission": request["instruction"], "pose": request["pose"], "map": known}
        )
    )
    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    body = {
        "model": model,
        "store": False,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{encoded}",
                    },
                ],
            }
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "waypoints",
                "strict": True,
                "schema": schema,
            }
        },
    }
    http = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
        },
    )
    with urllib.request.urlopen(http, timeout=timeout) as response:
        result = json.load(response)
    if result.get("status") != "completed":
        raise ValueError("Incomplete GPT response")
    parts = [
        p
        for item in result["output"]
        if item["type"] == "message"
        for p in item["content"]
    ]
    if len(parts) != 1 or parts[0]["type"] != "output_text":
        raise ValueError("GPT did not return a waypoint plan")
    rows = json.loads(parts[0]["text"])
    return np.array([[rows[k][c] for c in COLUMNS] for k in HORIZON_KEYS], dtype=float)


def predictor(args: argparse.Namespace) -> Callable[[dict, Path], np.ndarray]:
    if args.backend == "recorded":
        fixture = json.loads(args.recording.read_text())
        track = np.array(fixture["world_xyz_yaw"])
        track[:, 3] = np.unwrap(track[:, 3])

        def replay(request: dict, image: Path) -> np.ndarray:
            time.sleep(args.delay)
            return recorded_prediction(request, track, fixture["step_s"])

        return replay
    graph = scene_map(args.release)
    if args.backend == "gpt":
        assert os.environ.get("OPENAI_API_KEY"), "Set OPENAI_API_KEY to use GPT"
        assert args.model, (
            "Select a vision and Structured Outputs capable model with --model"
        )
        return lambda req, img: gpt_prediction(
            req, img, graph, args.model, args.timeout
        )
    from prismatic.models.load import load_vla
    from prismatic.vla.scene_waypoints import describe_scene

    assert args.checkpoint and args.checkpoint.is_file(), (
        "Supply a scene-finetuned .pt checkpoint"
    )
    model = load_vla(str(args.checkpoint)).to(args.model_device).eval()
    assert model.get_action_dim("drone_scene_waypoint") == 12
    description = describe_scene(graph)

    def local(request: dict, image: Path) -> np.ndarray:
        with Image.open(image) as frame:
            return model.predict_scene_waypoints(
                frame.convert("RGB"),
                request["instruction"],
                request["pose"],
                description,
            )

    return local


def policy_arguments(
    parser: argparse.ArgumentParser, baseline: str = "recorded"
) -> None:
    parser.add_argument(
        "--backend", choices=[baseline, "gpt", "openvla"], default=baseline
    )
    parser.add_argument(
        "--recording",
        type=Path,
        default=Path("configs/vla/inference/recorded_gate.json"),
    )
    parser.add_argument(
        "--release",
        type=Path,
        default=Path("outputs/datasets/controller_scene_waypoints_1000_v1"),
    )
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", ""))
    parser.add_argument(
        "--checkpoint", type=Path, default=os.environ.get("OPENVLA_CHECKPOINT")
    )
    parser.add_argument("--model-device", default="cuda:0")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument(
        "--delay",
        type=float,
        default=3.0,
        help="Injected wall seconds per recorded reply",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    policy_arguments(parser)
    parser.add_argument("--mailbox", required=True, type=Path)
    args = parser.parse_args()
    run = predictor(args)
    atomic_json(args.mailbox / "ready.json", {"backend": args.backend})
    index = 0
    while True:
        prefix = args.mailbox / f"{index:06d}"
        incoming = prefix.with_suffix(".request.json")
        if not incoming.exists():
            time.sleep(0.005)
            continue
        request = json.loads(incoming.read_text())
        reply: dict[str, Any] = {"episode": request["episode"], "index": index}
        try:
            rows = run(request, prefix.with_suffix(".png"))
            assert rows.shape == (3, 4) and np.isfinite(rows).all()
            reply["rows"] = rows.tolist()
        except Exception as exc:  # noqa: BLE001 -- return provider failures to the flight loop
            reply["error"] = f"{type(exc).__name__}: {exc}"
        atomic_json(prefix.with_suffix(".reply.json"), reply)
        index += 1


if __name__ == "__main__":
    main()
