"""Score the same geometric mission predicates on controller and policy trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from drone_vla.flight_validation import visible
from drone_vla.missions import Mission
from drone_vla.scene import Scene
from drone_vla.synthetic_recording import states
from drone_vla.trajectory import OPTICAL_TO_RIG, dump_json
from drone_vla.trajectory_validation import Geometry

DISTANCE_TOLERANCE_M = 0.15
STOP_SPEED_M_S = 0.12


def view_matches(camera: np.ndarray, phase: dict, mission: Mission) -> bool:
    target = phase["target"]
    requirements = phase["requirements"]
    attention = mission.data["attention"]
    delta = camera[:3, 3] - target["center"]
    distance = np.linalg.norm(delta[:2])
    if abs(distance - requirements["distance_m"]) > DISTANCE_TOLERANCE_M:
        return False
    tolerance = np.deg2rad(attention["view_tolerance_deg"])
    if phase["directional"]:
        error = np.arctan2(delta[1], delta[0]) - phase["expected_view_yaw"]
        if abs(np.angle(np.exp(1j * error))) > tolerance:
            return False
    if (
        phase["expected_elevation"]
        and np.arctan2(delta[2], distance) < phase["expected_elevation"] - tolerance
    ):
        return False
    centered, fraction = visible(camera, target, mission)
    if not centered or fraction < attention["minimum_landmark_fraction"]:
        return False
    return (
        "distractor" not in requirements
        or visible(camera, mission.target(requirements["distractor"]), mission)[1] > 0
    )


def score(
    meta: dict,
    mission: Mission,
    t: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    v: np.ndarray,
) -> dict:
    if len(t) < 2 or t[-1] - t[0] < 1.0:
        return {
            "success": False,
            "failures": ["insufficient flight time for terminal dwell"],
            "dwells": [],
            "passages": [],
            "terminal_max_speed_m_s": None,
        }
    failures = []
    try:
        passages = mission.geometry.score(
            p, t, meta["expected_passages"], mission.radius
        )
    except AssertionError as exc:
        passages = []
        failures.append(str(exc))
    # Both recorded streams include exact 10 Hz samples. Scan achieved poses in
    # time order so a valid alternative timing can complete the same mission.
    stride = round(0.1 / np.median(np.diff(t)))
    times = t[::stride]
    assert np.allclose(np.diff(times), 0.1)
    cameras = np.broadcast_to(np.eye(4), (len(times), 4, 4)).copy()
    cameras[:, :3, 3] = p[::stride]
    mount = (
        Rotation.from_euler(
            "y", -mission.data["camera"]["pitch_deg"], degrees=True
        ).as_matrix()
        @ OPTICAL_TO_RIG
    )
    cameras[:, :3, :3] = (
        Rotation.from_quat(np.roll(q[::stride], -1, axis=1)).as_matrix() @ mount
    )
    cursor = 0
    dwells = []
    phases = [phase for phase in meta["phases"] if phase["kind"] == "observe"]
    samples = 1 + round(mission.data["attention"]["minimum_dwell_s"] * 10)
    for phase in phases:
        good = np.array(
            [view_matches(c, phase, mission) for c in cameras[cursor:]], dtype=bool
        )
        starts = (
            np.flatnonzero(np.convolve(good, np.ones(samples), mode="valid") == samples)
            if len(good) >= samples
            else []
        )
        if not len(starts):
            failures.append(f"missing ordered dwell: {phase['id']}")
            break
        cursor += int(starts[0]) + samples
        dwells.append({"id": phase["id"], "completed_s": float(times[cursor - 1])})
        if phase is phases[-1] and not good[-samples:].all():
            failures.append("left final observation pose")
    peak = float(np.linalg.norm(v[t >= t[-1] - 1], axis=1).max())
    if peak > STOP_SPEED_M_S:
        failures.append("terminal speed")
    return {
        "success": not failures,
        "failures": failures,
        "dwells": dwells,
        "passages": passages,
        "terminal_max_speed_m_s": peak,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="Validate scoring before policy flights complete",
    )
    args = parser.parse_args()
    scene = Scene.read(
        Path("configs/vla/nighttime_net.json"),
        Path("configs/vla/gate_layouts/nighttime_pvc_practice.yaml"),
    )
    hardware = yaml.safe_load(Path("hardware/archer_b2.yaml").read_text())
    results = []
    for trial in json.loads((args.root / "protocol.json").read_text()):
        source = Path(trial["source"])
        meta = json.loads((source / "mission.json").read_text())
        data = meta["mission"]
        mission = Mission(
            data,
            scene,
            Geometry(json.loads((source / "geometry.json").read_text())),
            hardware,
        )
        state = states(source / "physx")
        t, p, q, v = (
            state[k]
            for k in ("t_sim", "position", "orientation_wxyz", "velocity_world")
        )
        row = {
            **trial,
            "controller": score(meta, mission, t, p, q, v),
            "stationary": score(
                meta,
                mission,
                t,
                np.broadcast_to(p[0], p.shape),
                np.broadcast_to(q[0], q.shape),
                np.zeros_like(v),
            ),
        }
        if not args.source_only:
            folder = args.root / trial["episode"]
            report = json.loads((folder / "report.json").read_text())
            if "error" in report:
                row["openvla"] = {"success": False, "failures": [report["error"]]}
            else:
                assert (
                    report["instruction"] == trial["instruction"]
                    and report["seed"] == trial["seed"]
                )
                trace = json.loads((folder / "trace.json").read_text())
                scored = score(
                    meta,
                    mission,
                    *(
                        np.array([step[k] for step in trace])
                        for k in ("t", "p", "q", "v")
                    ),
                )
                if not (
                    report["execution_passed"]
                    and report["disarmed"]
                    and report["reason"] == "duration"
                    and report["simulation_s"] >= trial["budget_s"] - 1e-6
                ):
                    scored["success"] = False
                    scored["failures"].append("flight incomplete: " + report["reason"])
                row["openvla"] = scored | {
                    k: report[k]
                    for k in (
                        "requests",
                        "accepted",
                        "collision",
                        "disarmed",
                        "simulation_s",
                    )
                }
        results.append(row)
    dump_json(
        args.root / ("controls.json" if args.source_only else "scores.json"), results
    )


if __name__ == "__main__":
    main()
