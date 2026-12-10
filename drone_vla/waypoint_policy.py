"""Resident model workers. The simulator owns observation IDs and response deadlines."""

import argparse
import base64
import json
import os
import subprocess
import tempfile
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
SINGLE_FRAME_PROMPTS = ("baseline", "settle", "calibrated")
CODEX_PROMPTS = (*SINGLE_FRAME_PROMPTS, "gate-history")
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
    assert manifest["horizons_s"] == [0.5, 1.0, 1.5] and manifest["world_frame"] in {
        "nighttime_net_world",
        "warehouse_night_2_world",
    }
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


def waypoint_schema() -> dict:
    row = {
        "type": "object",
        "properties": {k: {"type": "number"} for k in COLUMNS},
        "required": list(COLUMNS),
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": dict.fromkeys(HORIZON_KEYS, row),
        "required": list(HORIZON_KEYS),
        "additionalProperties": False,
    }


def waypoint_prompt(request: dict, graph: dict) -> str:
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
    return (
        "Predict three future drone waypoints for this image and mission. Each row is relative "
        "to the position and horizontal heading at image time. Forward, left and up are in "
        "metres, positive yaw turns left in radians. Map and pose share a metric world frame. "
        "Pose is world XYZ followed by world-from-body FLU Hamilton WXYZ.\n"
        + json.dumps(
            {"mission": request["instruction"], "pose": request["pose"], "map": known}
        )
    )


def metric_rows(message: str) -> np.ndarray:
    rows = json.loads(message)
    return np.array([[rows[k][c] for c in COLUMNS] for k in HORIZON_KEYS], dtype=float)


def with_gate_history(request: dict, earlier: list[list[float]]) -> dict:
    # Preserve the start and recent position while bounding the context on long flights.
    indices = np.linspace(0, len(earlier) - 1, min(12, len(earlier)), dtype=int)
    prior = [np.round(earlier[i], 3).tolist() for i in indices]
    return request | {
        "instruction": request["instruction"]
        + "\nEarlier measured vehicle XYZ positions in this flight, in time order: "
        + json.dumps(prior)
        + ". Use those observations and the current pose to decide whether you have already passed the requested opening. Continue through if still entering, or hold on the exit side after clearing it."
    }


def codex_prediction(
    request: dict,
    image: Path,
    graph: dict,
    model: str,
    timeout: float,
    prompt_style: str = "baseline",
) -> np.ndarray:
    # One independent exposure per session, outside the project working tree.
    with tempfile.TemporaryDirectory(prefix="waypoint-codex-") as directory:
        schema = Path(directory) / "waypoints.json"
        schema.write_text(json.dumps(waypoint_schema()))
        answer = Path(directory) / "answer.json"
        command = [
            "codex",
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--disable",
            "shell_tool",
            "--disable",
            "apps",
            "--disable",
            "plugins",
            "-c",
            'web_search="disabled"',
            "-c",
            'forced_login_method="chatgpt"',
            "--output-schema",
            str(schema),
            "--output-last-message",
            str(answer),
            "--image",
            str(image.resolve()),
        ]
        if model:
            command.extend(["--model", model])
        subprocess.run(
            [*command, "-"],
            cwd=directory,
            input=(
                "Plan only the next 1.5 seconds. The controller interpolates the three "
                "cumulative offsets and brakes to rest at the last one. For smooth tracking, "
                "aim for up to 0.15 m translation and 0.15 rad yaw change per half-second "
                "interval, including the first. Farther goals take multiple observations. "
                "For a gate passage, follow the opening axis until the vehicle center is "
                "at least half the gate thickness plus 0.4 m past the center plane. "
                "The 0.4 m allows room for the propellers and tracking error. Then hold.\n"
                + codex_guidance(prompt_style)
                + waypoint_prompt(request, graph)
            ),
            text=True,
            stdout=subprocess.DEVNULL,
            check=True,
            timeout=timeout,
        )
        return metric_rows(answer.read_text())


def codex_guidance(style: str) -> str:
    if style == "baseline":
        return ""
    assert style in CODEX_PROMPTS
    settle = (
        "Treat observation as a terminal camera viewpoint. For an approach, make "
        "progress from far away, ease to a stop where the whole landmark is clearly "
        "framed, and maintain that view for the rest of the mission. When the view "
        "is achieved, return three zero offsets. For a turn, rotate in place until "
        "the landmark is framed. A visible landmark is not a destination to fly into. "
        "After clearing a single requested gate, stay on the exit side and settle. "
        "For a sequence, advance to the next clause after completing the current one. "
        "The movement limits are ceilings; shorter moves and zero motion are valid.\n"
    )
    if style == "settle":
        return settle
    # Typical end views measured on the controller release's training split.
    return settle + (
        "For this simulator's toy landmarks, a plain dog view is from 1.10 m "
        "horizontal range, a dinosaur view from 1.00 m, at about world z=0.65 m. "
        "For a view from above, maintain the landmark's horizontal range and aim "
        "for a viewing elevation of 35 degrees above its map center. "
        "Use the current pose and landmark XY to calculate horizontal range. "
        "Move toward the landmark by only the excess range, or back away by only "
        "the shortfall, keeping the camera facing it. Correct height separately. "
        "Clip the translation vector to the step limit. Close small residuals "
        "smoothly; when within a few centimetres of the desired view and facing "
        "the landmark, hold still. A turn-and-find asks only for a yaw change.\n"
    )


def gpt_prediction(
    request: dict, image: Path, graph: dict, model: str, timeout: float
) -> np.ndarray:
    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    body = {
        "model": model,
        "store": False,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": waypoint_prompt(request, graph)},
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
                "schema": waypoint_schema(),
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
    return metric_rows(parts[0]["text"])


def policy_model(args: argparse.Namespace) -> str:
    return args.model or (
        os.environ.get("OPENAI_MODEL", "") if args.backend == "gpt" else ""
    )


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
    if args.backend == "codex":
        status = subprocess.run(
            ["codex", "login", "status"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
            check=False,
        )
        assert (
            status.returncode == 0
            and "logged in using chatgpt" in status.stdout.lower()
        ), "Run codex login and sign in with ChatGPT before starting the Codex worker"
        episode = ""
        last_stamp = -np.inf
        earlier: list[list[float]] = []

        def codex(req: dict, img: Path) -> np.ndarray:
            nonlocal episode, last_stamp
            if args.codex_prompt == "gate-history":
                if req["episode"] != episode or req["stamp"] <= last_stamp:
                    earlier.clear()
                episode, last_stamp = req["episode"], req["stamp"]
                req = with_gate_history(req, earlier)
                earlier.append(req["pose"][:3])
            return codex_prediction(
                req, img, graph, args.model, args.timeout, args.codex_prompt
            )

        return codex
    if args.backend == "gpt":
        assert os.environ.get("OPENAI_API_KEY"), "Set OPENAI_API_KEY to use GPT"
        model_id = policy_model(args)
        assert model_id, (
            "Select a vision and Structured Outputs capable model with --model"
        )
        return lambda req, img: gpt_prediction(req, img, graph, model_id, args.timeout)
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
        "--backend", choices=[baseline, "codex", "gpt", "openvla"], default=baseline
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
    parser.add_argument("--model", default="", help="Model override for GPT or Codex")
    parser.add_argument("--codex-prompt", choices=CODEX_PROMPTS, default="baseline")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=os.environ.get("OPENVLA_CHECKPOINT")
        or "outputs/models/vla_12_5/checkpoints/step-011926.pt",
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
