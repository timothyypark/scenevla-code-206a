"""Score the same geometric mission predicates on controller and policy trajectories."""

import argparse
import json
from collections import Counter
from collections.abc import Iterator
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


def target_visible(camera: np.ndarray, phase: dict, mission: Mission) -> bool:
    centered, fraction = visible(camera, phase["target"], mission)
    return bool(
        centered and fraction >= mission.data["attention"]["minimum_landmark_fraction"]
    )


def view_matches(camera: np.ndarray, phase: dict, mission: Mission) -> bool:
    requirements = phase["requirements"]
    delta = camera[:3, 3] - phase["target"]["center"]
    distance = np.linalg.norm(delta[:2])
    if (
        "distance_m" in requirements
        and abs(distance - requirements["distance_m"]) > DISTANCE_TOLERANCE_M
    ):
        return False
    tolerance = np.deg2rad(mission.data["attention"]["view_tolerance_deg"])
    if phase.get("directional"):
        error = np.arctan2(delta[1], delta[0]) - phase["expected_view_yaw"]
        if abs(np.angle(np.exp(1j * error))) > tolerance:
            return False
    if (
        phase.get("expected_elevation", 0)
        and np.arctan2(delta[2], distance) < phase["expected_elevation"] - tolerance
    ):
        return False
    return target_visible(camera, phase, mission) and (
        "distractor" not in requirements
        or visible(camera, mission.target(requirements["distractor"]), mission)[1] > 0
    )


def first_dwell(mask: np.ndarray, duration_s: float) -> int:
    """End index of the first uninterrupted dwell at 10 Hz, or -1."""
    count = 1 + int(np.ceil(duration_s * 10))
    if len(mask) < count:
        return -1
    starts = np.flatnonzero(np.convolve(mask, np.ones(count), mode="valid") == count)
    return int(starts[0] + count - 1) if len(starts) else -1


def qualifying_runs(mask: np.ndarray) -> Iterator[tuple[int, int]]:
    """Contiguous sample indices, with a new run after every failed predicate."""
    edges = np.flatnonzero(np.diff(mask.astype(int), prepend=0, append=0))
    return zip(edges[::2], edges[1::2], strict=True)


def approach_end(cameras: np.ndarray, phase: dict, mission: Mission) -> int:
    # The authored approach moves 25 cm inward on the requested side.
    delta = cameras[:, :3, 3] - phase["target"]["center"]
    radius = np.linalg.norm(delta[:, :2], axis=1)
    azimuth = np.arctan2(delta[:, 1], delta[:, 0])
    error = np.angle(np.exp(1j * (azimuth - phase["expected_view_yaw"])))
    good = np.abs(error) <= np.deg2rad(mission.data["attention"]["view_tolerance_deg"])
    for i in np.flatnonzero(good):
        good[i] = target_visible(cameras[i], phase, mission)
    for lo, hi in qualifying_runs(good):
        r = radius[lo:hi]
        valid = (np.maximum.accumulate(r) - r >= 0.15) & (
            abs(r - phase["requirements"]["distance_m"]) <= DISTANCE_TOLERANCE_M
        )
        if valid.any():
            return int(lo + np.flatnonzero(valid)[0])
    return -1


def retreat_end(xyz: np.ndarray, phase: dict, mission: Mission) -> int:
    gate = mission.aperture(phase["requirements"])
    local = (xyz - gate["center"]) @ np.array(gate["rotation"])
    depth = -(xyz - gate["center"]) @ np.array(phase["gate_plane"]["normal"])
    clearance = phase["gate_plane"]["minimum_standoff_m"]
    retreat = (
        mission.data["reference"]["retreat_m"]
        - 2 * mission.data["limits"]["tracking_m"]
    )
    # First approach the protected slab off-axis; then retreat on the entry
    # side before a later, independently verified directed gate passage.
    band = (
        (depth >= clearance)
        & (abs(local[:, 2]) <= gate["half"][2])
        & (abs(local[:, 0]) >= gate["half"][0] - mission.radius)
        & (abs(local[:, 0]) <= gate["half"][0] + mission.radius)
    )
    for lo, hi in qualifying_runs(band):
        d = depth[lo:hi]
        near = (d <= mission.data["reference"]["gate_standoff_m"] + 0.08) & (
            np.maximum.accumulate(d) - d >= retreat
        )
        if near.any():
            closest = np.minimum.accumulate(np.where(near, d, np.inf))
            backed = np.flatnonzero(d - closest >= retreat)
            if len(backed):
                return int(lo + backed[0])
    return -1


def orbit_end(cameras: np.ndarray, phase: dict, mission: Mission) -> int:
    delta = cameras[:, :3, 3] - phase["orbit_center"]
    radius = np.linalg.norm(delta[:, :2], axis=1)
    arc = phase["orbit_arc_rad"]
    required = abs(arc) - np.deg2rad(5)
    for lo, hi in qualifying_runs(abs(radius - phase["orbit_radius_m"]) <= 0.06):
        angle = np.sign(arc) * np.unwrap(np.arctan2(delta[lo:hi, 1], delta[lo:hi, 0]))
        ends = np.flatnonzero(angle - np.minimum.accumulate(angle) >= required)
        if len(ends):
            seen = np.array([target_visible(c, phase, mission) for c in cameras[lo:hi]])
            for end in ends:
                start = int(np.argmin(angle[: end + 1]))
                if (
                    seen[start : end + 1].mean()
                    >= mission.data["attention"]["minimum_visible_fraction"]
                ):
                    return int(lo + end)
    return -1


def ordered_phases(
    meta: dict,
    mission: Mission,
    times: np.ndarray,
    cameras: np.ndarray,
    speed: np.ndarray,
    passages: list[dict],
) -> tuple[list[dict], list[str]]:
    completed = []
    cursor = 0
    return_point = np.zeros(3)
    last_view = np.zeros(3)
    last_target = ""
    dwell_s = mission.data["attention"]["minimum_dwell_s"]
    passages_by_step = {event["step_id"]: event for event in passages}
    scored = {
        "observe",
        "search_away",
        "out_of_view",
        "reobserve",
        "directional_approach",
        "misaligned_approach",
        "orbit",
        "gate_cross",
        "stop",
    }
    phases = [phase for phase in meta["phases"] if phase["kind"] in scored]
    for phase in phases:
        kind = phase["kind"]
        remaining = cameras[cursor:]
        xyz = remaining[:, :3, 3]
        if not len(xyz):
            return completed, [f"missing {phase['id']} ({kind})"]
        terminal = phase is phases[-1]
        if kind == "gate_cross":
            event = passages_by_step.get(phase["id"])
            if event is None or event["t_sim"] < times[cursor] - 1e-8:
                return completed, [f"missing ordered passage: {phase['id']}"]
            end = min(
                len(xyz) - 1, int(np.searchsorted(times[cursor:], event["exit_t_sim"]))
            )
        elif kind == "orbit":
            end = orbit_end(remaining, phase, mission)
        elif kind == "misaligned_approach":
            end = retreat_end(xyz, phase, mission)
        elif kind == "directional_approach":
            end = approach_end(remaining, phase, mission)
        else:
            duration = dwell_s
            if kind in {"search_away", "out_of_view"}:
                mask = np.array(
                    [visible(c, phase["target"], mission)[1] == 0 for c in remaining]
                )
                if kind == "search_away":
                    mask = mask[: 1 + round(duration * 10)]
                if kind == "out_of_view":
                    mask &= (
                        np.linalg.norm(xyz - return_point, axis=1)
                        > DISTANCE_TOLERANCE_M
                    )
            elif kind == "stop":
                duration = phase["requirements"].get("duration_s", 2)
                mask = (
                    np.linalg.norm(xyz - phase["requirements"]["position_m"], axis=1)
                    <= DISTANCE_TOLERANCE_M
                )
                mask &= speed[cursor:] <= STOP_SPEED_M_S
            else:
                mask = np.array([view_matches(c, phase, mission) for c in remaining])
                if kind == "reobserve":
                    mask &= (
                        np.linalg.norm(xyz - return_point, axis=1)
                        <= DISTANCE_TOLERANCE_M
                    )
                if phase.get("directional") and last_target == phase["target"]["name"]:
                    mask &= (
                        np.linalg.norm(xyz - last_view, axis=1) > DISTANCE_TOLERANCE_M
                    )
            end = first_dwell(mask, duration)
            if end >= 0:
                if kind == "observe":
                    last_view = xyz[end]
                    last_target = phase["target"]["name"]
                    if phase["requirements"]["type"] == "leave_return":
                        return_point = last_view
                if terminal and not mask[-(1 + round(duration * 10)) :].all():
                    completed.append(
                        {"id": phase["id"], "completed_s": float(times[cursor + end])}
                    )
                    return completed, [
                        "left final observation pose"
                        if kind != "stop"
                        else "left final stop location"
                    ]
        if end < 0:
            return completed, [f"missing {phase['id']} ({kind})"]
        cursor += end
        completed.append({"id": phase["id"], "completed_s": float(times[cursor])})
        cursor += 1
    return completed, []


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
            "completed_phases": [],
            "passages": [],
            "terminal_max_speed_m_s": None,
        }
    failures = []
    passages = []
    try:
        passages.extend(
            mission.geometry.passages(p, t, meta["expected_passages"], mission.radius)
        )
    except AssertionError as exc:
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
    completed, phase_failures = ordered_phases(
        meta, mission, times, cameras, np.linalg.norm(v[::stride], axis=1), passages
    )
    failures.extend(phase_failures)
    peak = float(np.linalg.norm(v[t >= t[-1] - 1], axis=1).max())
    if peak > STOP_SPEED_M_S:
        failures.append("terminal speed")
    return {
        "success": not failures,
        "failures": failures,
        "completed_phases": completed,
        "passages": passages,
        "terminal_max_speed_m_s": peak,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--backend", choices=("openvla", "codex"), default="openvla")
    parser.add_argument(
        "--expert-root",
        type=Path,
        help="Read archived expert mission, geometry and state from folders named by episode ID",
    )
    parser.add_argument(
        "--completed-only",
        action="store_true",
        help="Score the available flight reports into a separate progress file",
    )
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
        folder = args.root / trial["episode"]
        if args.completed_only and not (folder / "report.json").is_file():
            continue
        source = (
            args.expert_root / trial["episode"]
            if args.expert_root
            else Path(trial["source"])
        )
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
            report = json.loads((folder / "report.json").read_text())
            if "error" in report:
                row[args.backend] = {"success": False, "failures": [report["error"]]}
            else:
                assert (
                    report["backend"] == args.backend
                    and report["instruction"] == trial["instruction"]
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
                decisions = json.loads((folder / "decisions.json").read_text())
                scored["plan_statuses"] = dict(
                    Counter(event["status"] for event in decisions)
                )
                row[args.backend] = scored | {
                    k: report[k]
                    for k in (
                        "requests",
                        "accepted",
                        "collision",
                        "disarmed",
                        "simulation_s",
                        "reason",
                        "rms_tracking_m",
                    )
                }
        results.append(row)
    filename = "controls.json" if args.source_only else "scores.json"
    dump_json(
        args.root / ("progress.json" if args.completed_only else filename), results
    )


if __name__ == "__main__":
    main()
