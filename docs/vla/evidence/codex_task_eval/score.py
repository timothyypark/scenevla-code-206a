"""Score the fixed Codex flight protocol using the measured, time-stamped aircraft poses."""

import argparse
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from drone_vla.scene import Scene
from drone_vla.trajectory import dump_json
from drone_vla.trajectory_validation import Geometry
from drone_vla.waypoint_execution import CONTROL_DT, heading
from drone_vla.waypoint_policy import scene_map


def angle_error_deg(a: np.ndarray, b: np.ndarray | float) -> float:
    return float(np.rad2deg(np.abs(np.angle(np.exp(1j * (a - b))))).max())


def score_trial(
    root: Path,
    name: str,
    seed: int,
    protocol: dict,
    geometry: Geometry,
    radius: float,
    landmarks: dict[str, np.ndarray],
) -> dict[str, Any]:
    label = f"{name}-{seed}"
    folder = root / label
    task = protocol["tasks"][name]
    run = json.loads((root / f"{label}.run.json").read_text())
    row: dict[str, Any] = {"task": name, "seed": seed, "success": False, **run}
    report_path = folder / "report.json"
    if not report_path.exists():
        row["failure"] = (
            "episode wall limit" if run["wall_limit_reached"] else "no flight report"
        )
        return row
    report = json.loads(report_path.read_text())
    if "error" in report:
        row["failure"] = report["error"]
        return row
    assert (report["seed"], report["instruction"], report["model"]) == (
        seed,
        task["instruction"],
        protocol["model"],
    )
    for field in (
        "reason",
        "requests",
        "accepted",
        "disarmed",
        "collision",
        "rms_tracking_m",
        "simulation_s",
    ):
        row[field] = report[field]
    decisions = json.loads((folder / "decisions.json").read_text())
    row["decisions"] = dict(Counter(event["status"] for event in decisions))
    if (
        run["wall_limit_reached"]
        or not report["execution_passed"]
        or not report["disarmed"]
        or report["simulation_s"] + 1e-6 < task["duration_s"]
    ):
        row["failure"] = (
            "episode wall limit" if run["wall_limit_reached"] else report["reason"]
        )
        return row

    trace = json.loads((folder / "trace.json").read_text())
    stamps = np.array([step["t"] for step in trace])
    position = np.array([step["p"] for step in trace])
    assert np.allclose(np.diff(stamps), CONTROL_DT)
    terminal = stamps >= task["duration_s"] - protocol["terminal_window_s"] - 1e-7
    assert sum(terminal) >= round(protocol["terminal_window_s"] / CONTROL_DT)
    speed = np.linalg.norm(np.array([step["v"] for step in trace])[terminal], axis=1)
    if "gate" in task:
        row["plane_crossings"] = [
            {k: hit[k] for k in ("gate", "opening", "direction")}
            for a, b in pairwise(position)
            for hit in geometry.crossings(a, b, radius)
        ]
        expected = [
            {key: task[key] for key in ("gate", "opening", "direction")} | {"id": name}
        ]
        if task.get("return_to_start"):
            expected.append({**expected[0], "direction": "reverse", "id": "return"})
        try:
            row["passages"] = geometry.score(position, stamps, expected, radius)
            row["success"] = len(row["passages"]) == len(expected)
        except AssertionError as exc:
            row["failure"] = str(exc)
            return row
        if task.get("return_to_start"):
            start = np.array(protocol["start"][:3])
            distance = float(np.linalg.norm(position[terminal] - start, axis=1).max())
            row["metrics"] = {
                "terminal_distance_m": distance,
                "max_terminal_speed_m_s": float(speed.max()),
            }
            if (
                distance > task["position_tolerance_m"]
                or speed.max() > protocol["hold_speed_limit_m_s"]
            ):
                row["success"], row["failure"] = (
                    False,
                    "did not hold at starting position",
                )
        if task.get("hold_after_exit"):
            opening = next(
                a
                for a in geometry.data["apertures"]
                if (a["gate"], a["opening"]) == (task["gate"], task["opening"])
            )
            local = (position[terminal] - opening["center"]) @ opening["rotation"]
            sign = 1 if task["direction"] == "forward" else -1
            margin = float((sign * local[:, 1]).min() - opening["half"][1] - radius)
            row["metrics"] = {
                "terminal_exit_margin_m": margin,
                "max_terminal_speed_m_s": float(speed.max()),
            }
            if margin <= 0.001 or speed.max() > protocol["hold_speed_limit_m_s"]:
                row["success"], row["failure"] = False, "did not hold beyond exit"
        return row

    # Hold conditions apply to every observed tick of the final half second.
    # "Keep your starting position" also bounds drift on the way to the goal.
    start = np.asarray(protocol["start"])
    yaw = np.array(
        [
            heading(np.asarray(step["q"]))
            for step, keep in zip(trace, terminal, strict=True)
            if keep
        ]
    )
    metrics = {"max_terminal_speed_m_s": float(speed.max())}
    limits = {"max_terminal_speed_m_s": protocol["hold_speed_limit_m_s"]}
    if name == "climb":
        metrics.update(
            altitude_error_m=float(
                abs(position[terminal, 2] - task["target_z_m"]).max()
            ),
            horizontal_drift_m=float(
                np.linalg.norm(position[:, :2] - start[:2], axis=1).max()
            ),
            heading_error_deg=angle_error_deg(yaw, start[3]),
        )
        limits.update(
            altitude_error_m=task["height_tolerance_m"],
            horizontal_drift_m=task["max_horizontal_drift_m"],
            heading_error_deg=task["heading_tolerance_deg"],
        )
    else:
        to_target = landmarks[task["target_object"]][:2] - position[terminal, :2]
        metrics["bearing_error_deg"] = angle_error_deg(
            yaw, np.arctan2(to_target[:, 1], to_target[:, 0])
        )
        limits["bearing_error_deg"] = task["bearing_tolerance_deg"]
        if name == "face_dog":
            metrics["position_drift_m"] = float(
                np.linalg.norm(position - start[:3], axis=1).max()
            )
            limits["position_drift_m"] = task["max_position_drift_m"]
        else:
            assert name == "approach_dino"
            metrics["distance_error_m"] = float(
                abs(np.linalg.norm(to_target, axis=1) - task["target_distance_m"]).max()
            )
            metrics["altitude_error_m"] = float(abs(position[:, 2] - start[2]).max())
            limits.update(
                distance_error_m=task["distance_tolerance_m"],
                altitude_error_m=task["height_tolerance_m"],
            )
    row["metrics"] = metrics
    missed = [key for key, value in metrics.items() if value > limits[key]]
    row["success"] = not missed
    if missed:
        row["failure"] = ", ".join(missed)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    scene = Scene.read(
        Path("configs/vla/nighttime_net.json"),
        Path("configs/vla/gate_layouts/nighttime_pvc_practice.yaml"),
    )
    geometry = Geometry.from_scene(scene)
    hw = yaml.safe_load(Path("hardware/archer_b2.yaml").read_text())
    radius = float(np.linalg.norm(hw["physical"]["collision_envelope_m"]) / 2)
    graph = scene_map(Path("outputs/datasets/controller_scene_waypoints_1000_v1"))
    landmarks = {obj["id"]: np.array(obj["position"]) for obj in graph["objects"]}
    trials = [
        score_trial(args.root, name, seed, protocol, geometry, radius, landmarks)
        for seed in protocol["seeds"]
        for name in protocol["tasks"]
    ]
    dump_json(
        args.root / "flights.json",
        {
            "successes": sum(row["success"] for row in trials),
            "attempts": len(trials),
            "trials": trials,
        },
    )


if __name__ == "__main__":
    main()
