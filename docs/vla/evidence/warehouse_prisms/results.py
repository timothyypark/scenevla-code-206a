"""Score all measured warehouse flights, verify their images, and index the presentation videos."""

import csv
from itertools import product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from docs.vla.evidence.warehouse_prisms.course import (
    MEDIA,
    MODEL,
    NAMES,
    PROTOCOL,
    RADIUS,
    ROOT,
    STUDY,
    VERIFY,
    WIDE_WORLD_TASK,
    WORLD_EYE,
    WORLD_TARGET,
    geometry,
    read,
    scene,
    world_focal_px,
)
from drone_vla.flight_validation import visible
from drone_vla.gates import DRONE_SIZE
from drone_vla.missions import Mission
from drone_vla.trajectory import OPTICAL_TO_RIG


def overhead_margin(trace: list[dict], focal_px: float) -> float:
    """Closest approach of the rotated airframe envelope to a world-camera image edge."""
    forward = np.subtract(WORLD_TARGET, WORLD_EYE)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    camera_axes = np.stack([right, np.cross(forward, right), forward], axis=1)
    body = np.array(list(product((-1, 1), repeat=3))) * DRONE_SIZE / 2
    rotations = Rotation.from_quat(
        np.roll([r["q"] for r in trace], -1, axis=1)
    ).as_matrix()
    xyz = np.array([r["p"] for r in trace])
    corners = xyz[:, None, :] + body @ rotations.transpose(0, 2, 1)
    camera = (corners.reshape(-1, 3) - WORLD_EYE) @ camera_axes
    assert np.all(camera[:, 2] > 0)
    offset = focal_px * camera[:, :2] / camera[:, 2:]
    return float(np.min([320, 180] - np.abs(offset)))


def score(t: dict, backend: str, mission: Mission, graph: dict) -> dict:
    folder = ROOT / backend / t["task"]
    r = read(folder / "report.json")
    assert (
        r["backend"] == backend
        and r["instruction"] == t["instruction"]
        and r["seed"] == t["seed"]
    )
    assert r["provenance"] == read(STUDY / "release.json")["provenance"]
    assert r["mode"] == "pause" and r["disarmed"] and r["min_query_period_s"] == 3.2
    if backend == "codex":
        assert r["model"] == "gpt-6.2-astra" and r["codex_prompt"] == "calibrated"
    else:
        assert Path(r["checkpoint"]).resolve() == MODEL.resolve()
    tr = read(folder / "trace.json")
    margin = overhead_margin(tr, world_focal_px(t["task"] == WIDE_WORLD_TASK))
    assert margin > 0, (folder, "airframe clipped in overhead view", margin)
    ts = np.array([p["t"] for p in tr])
    xyz = np.array([p["p"] for p in tr])
    speed = np.linalg.norm([p["v"] for p in tr], axis=1)
    end = ts >= ts[-1] - 1.0 - 1.0e-8
    expected = (
        read(VERIFY / (t["opening"] + ".json"))["expected_passages"]
        if t["opening"]
        else []
    )
    events = []
    fail = []
    try:
        events.extend(mission.geometry.passages(xyz, ts, expected, RADIUS))
    except AssertionError as exc:
        fail.append(str(exc))
    if t["target"]:
        obj = next(
            o
            for o in graph["objects"]
            if o["id"].endswith("dog" if t["target"] == "dog" else "dino")
        )
        target = {
            "center": obj["position"],
            "half": np.array(obj["extent"]) / 2,
            "name": obj["id"],
        }
        mount = (
            Rotation.from_euler("y", -t["pitch"], degrees=True).as_matrix()
            @ OPTICAL_TO_RIG
        )

        def in_view(i: int) -> bool:
            pose = np.eye(4)
            pose[:3, :3] = (
                Rotation.from_quat(np.roll(tr[i]["q"], -1)).as_matrix() @ mount
            )
            pose[:3, 3] = xyz[i]
            centered, fraction = visible(pose, target, mission)
            return centered and fraction >= 0.5

        if not all(in_view(i) for i in np.where(end)[0]):
            fail.append("final target view")
        if events and events[-1]["exit_t_sim"] > ts[end][0]:
            fail.append("view dwell after gate")
        dr = xyz - np.array(obj["position"])
        if (
            t["task"] == "approach_dog"
            and np.linalg.norm(dr[0, :2]) - np.linalg.norm(dr[end, :2], axis=1).max()
            < 0.15
        ):
            fail.append("approach distance")
        if t["task"] == "observe_above" and np.min(
            np.arctan2(dr[end, 2], np.linalg.norm(dr[end, :2], axis=1))
        ) < np.deg2rad(20):
            fail.append("above target")
        if t["task"] == "find_dog" and in_view(0):
            fail.append("search start")
    if speed[end].max() > 0.12:
        fail.append("terminal speed")
    if r["reason"] != "duration" or r["simulation_s"] < t["budget_s"] - 0.001:
        fail.append(r["reason"])
    return {
        "task": t["task"],
        "backend": NAMES[backend],
        "success": not fail,
        "verified_passages": len(events),
        "failures": " | ".join(fail),
        "terminal_speed_m_s": round(float(speed[end].max()), 3),
        "sim_s": round(r["simulation_s"], 2),
        "world_frame_margin_px": round(margin, 1),
        "requests": r["requests"],
        "accepted": r["accepted"],
        "median_request_s": round(
            float(
                np.median(
                    [d["wall_latency_s"] for d in read(folder / "decisions.json")]
                )
            ),
            3,
        ),
    }


def verify_exposures(t: dict, backend: str, requests: int) -> float:
    """Check the presentation replay against actual images shown to the model."""
    folder = ROOT / backend / t["task"]
    cap = cv2.VideoCapture(
        str(MEDIA / t["task"] / "sources" / f"{NAMES[backend]}-first-person.mp4")
    )
    reqs = sorted((folder / "requests").glob("*.request.json"))
    assert len(reqs) == requests
    anchors = []
    for idx in sorted({0, len(reqs) // 2, len(reqs) - 1}):
        req = reqs[idx]
        stamp = read(req)["stamp"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(30 * stamp))
        ok, img = cap.read()
        assert ok
        replay = cv2.resize(img[:360], (224, 224), interpolation=cv2.INTER_AREA)
        original = cv2.imread(str(req).replace(".request.json", ".png"))
        anchors.append(float(np.corrcoef(replay.flatten(), original.flatten())[0, 1]))
    cap.release()
    assert min(anchors) > 0.92, (folder, anchors)
    return round(min(anchors), 4)


def write_backend_report(backend: str, rows: list[dict], protocol: list[dict]) -> None:
    name = NAMES[backend]
    flights = [row for row in rows if row["backend"] == name]
    assert len(flights) == len(protocol)
    passed = sum(row["success"] for row in flights)
    requests = sum(row["requests"] for row in flights)
    accepted = sum(row["accepted"] for row in flights)
    lines = [
        f"# {name} on Warehouse Night 2",
        "",
        f"{name} completed {passed} of {len(flights)} matched simulator missions. The controller accepted {accepted} of {requests} waypoint sets.",
        "",
        "| Mission family | Completed | Requested gate fully cleared |",
        "|---|---:|---:|",
    ]
    families = {"Dog observation": [], "Single opening": [], "Gate then landmark": []}
    for trial, row in zip(protocol, flights, strict=True):
        assert trial["task"] == row["task"]
        family = (
            "Dog observation"
            if not trial["opening"]
            else ("Gate then landmark" if trial["target"] else "Single opening")
        )
        families[family].append(row)
    for family, members in families.items():
        exits = (
            "—"
            if family == "Dog observation"
            else f"{sum(r['verified_passages'] for r in members)}/{len(members)}"
        )
        lines.append(
            f"| {family} | {sum(r['success'] for r in members)}/{len(members)} | {exits} |"
        )
    lines.extend(["", "| Mission | Outcome | Reason |", "|---|---|---|"])
    movie = "1-DroneVLN.mp4" if backend == "openvla" else "3-Astra.mp4"
    for row in flights:
        slug = row["task"]
        reason = row["failures"].replace(" | ", " · ") or "All task criteria met"
        lines.append(
            f"| [{slug.replace('_', ' ')}](videos-30fps/{slug}/{movie}) | {'Pass' if row['success'] else 'Miss'} | {reason} |"
        )
    (STUDY / f"{name.lower()}.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    mission = Mission(
        {
            "camera": {"resolution": [640, 360], "hfov_deg": 90},
            "attention": {"center_margin_fraction": 0.08},
        },
        scene(),
        geometry(),
        {},
    )
    rows = []
    lines = [
        "# Warehouse Night 2 flight videos",
        "",
        "Each row links the three synchronized 30 fps comparisons and the four individually labeled source feeds. The shorter flight freezes with its end label in the world comparison.",
        "",
        "| Mission | DroneVLN first person + world | DroneVLN world + Astra world | Astra first person + world | Source feeds | DroneVLN / Astra result |",
        "|---|---|---|---|---|---|",
    ]
    graph = read(STUDY / "scene_graph.json")
    evidence = STUDY / "flight-evidence.zip"
    staging = evidence.with_suffix(".partial.zip")
    with ZipFile(staging, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
        for fixture in read(VERIFY / "control_passages.json"):
            for name in ("report.json", "trace.json", "decisions.json"):
                path = ROOT / "control" / fixture / name
                z.write(path, path.relative_to(ROOT))
        for t in read(PROTOCOL):
            slug = t["task"]
            pair = []
            for b in NAMES:
                row = score(t, b, mission, graph)
                row["min_frame_correlation"] = verify_exposures(t, b, row["requests"])
                rows.append(row)
                pair.append("Pass" if row["success"] else "Miss")
                ep = ROOT / b / slug
                for file in [
                    ep / "report.json",
                    ep / "trace.json",
                    ep / "decisions.json",
                    *sorted((ep / "requests").glob("*.png")),
                    *sorted((ep / "requests").glob("*.request.json")),
                    *sorted((ep / "requests").glob("*.reply.json")),
                ]:
                    z.write(file, file.relative_to(ROOT))
            desc = t["instruction"] + (
                " (offset start)" if slug.startswith("offset") else ""
            )
            lines.append(
                f"| {desc} | [Watch]({slug}/1-DroneVLN.mp4) | [Watch]({slug}/2-worlds.mp4) | [Watch]({slug}/3-Astra.mp4) | [Sources]({slug}/sources/) | {' / '.join(pair)} |"
            )
    assert len(rows) == 22 and len(list(MEDIA.rglob("*.mp4"))) == 77
    with ZipFile(staging) as archive:
        assert archive.testzip() is None
    staging.replace(evidence)
    with (STUDY / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for backend in NAMES:
        write_backend_report(backend, rows, read(PROTOCOL))
    (MEDIA / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
