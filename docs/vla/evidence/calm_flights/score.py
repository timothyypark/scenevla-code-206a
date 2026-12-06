"""Score paired missions from the executed flight path and its final half second."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from drone_vla.scene import Scene
from drone_vla.trajectory_validation import Geometry
from drone_vla.waypoint_execution import heading


def score(folder: Path, task: dict, geometry: Geometry, radius: float) -> dict:
    report = json.loads((folder / "report.json").read_text())
    assert report["instruction"] == task["instruction"] and report["wind_m_s2"] == 0.0
    trace = json.loads((folder / "trace.json").read_text())
    stamps = np.array([row["t"] for row in trace])
    xyz = np.array([row["p"] for row in trace])
    # Holding in place constrains the entire flight. Other tasks must settle
    # at the target for the complete final half second of the mission.
    terminal = stamps >= task["duration"] - 0.5 - 1e-7
    window = (
        np.ones(len(trace), dtype=bool) if task["goal"] == task["start"] else terminal
    )
    angles = np.array([heading(np.asarray(row["q"])) for row in trace])
    goal = np.array(task["goal"])
    error = np.linalg.norm(xyz[window] - goal[:3], axis=1)
    angle = np.rad2deg(abs(np.angle(np.exp(1j * (angles[window] - goal[3])))))
    speed = np.linalg.norm(np.array([row["v"] for row in trace])[terminal], axis=1)
    reached = bool(
        len(error)
        and len(speed) >= 25
        and error.max() <= 0.15
        and angle.max() <= 15
        and speed.max() <= 0.12
    )
    passage = None
    if "gate" in task:
        try:
            passage = geometry.score(xyz, stamps, [task["gate"]], radius)
        except AssertionError:
            passage = []
        reached &= bool(passage)
    return {
        "success": bool(
            reached
            and report["execution_passed"]
            and report["disarmed"]
            and report["reason"] == "duration"
        ),
        "reason": report["reason"],
        "collision": report["collision"],
        "disarmed": report["disarmed"],
        "accepted": report["accepted"],
        "requests": report["requests"],
        "max_position_error_m": float(error.max()) if len(error) else None,
        "max_heading_error_deg": float(angle.max()) if len(angle) else None,
        "max_terminal_speed_m_s": float(speed.max()) if len(speed) else None,
        "passage": passage,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    tasks = json.loads(Path(__file__).with_name("tasks.json").read_text())
    scene = Scene.read(
        Path("configs/vla/nighttime_net.json"),
        Path("configs/vla/gate_layouts/nighttime_pvc_practice.yaml"),
    )
    geometry = Geometry.from_scene(scene)
    radius = (
        np.linalg.norm(
            yaml.safe_load(Path("hardware/archer_b2.yaml").read_text())["physical"][
                "collision_envelope_m"
            ]
        )
        / 2
    )
    results = {
        f"{backend}-{name}": score(
            args.root / f"{backend}-{name}", task, geometry, float(radius)
        )
        for backend in ("codex", "openvla")
        for name, task in tasks.items()
    }
    (args.root / "scores.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
