"""Verify the warehouse course, run matched simulator flights and make their replays."""

import argparse
import json
import os
import subprocess
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from docs.vla.evidence.ben_checkpoint_comparison.combine_views import make_group
from docs.vla.evidence.ben_checkpoint_comparison.render_views import (
    NAMES,
    Flight,
    course_renderer,
    source_video,
)
from drone_vla.gates import bounds, colliders
from drone_vla.scene import Scene
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import OPTICAL_TO_RIG, dump_json
from drone_vla.trajectory_validation import Geometry

COURSE = os.getenv("WAREHOUSE_COURSE", "warehouse_prisms")
assert COURSE in {"warehouse_prisms", "warehouse_photo_layout", "warehouse_blue_mat"}
BLUE_MAT = COURSE == "warehouse_blue_mat"
PHOTO_LAYOUT = COURSE != "warehouse_prisms"
STUDY = Path("docs/vla/evidence") / COURSE
ROOT = Path("outputs/waypoint_validation") / COURSE
SCENE = Path("configs/vla") / (
    "warehouse_night_2_photo.json" if PHOTO_LAYOUT else "warehouse_night_2.json"
)
LAYOUT = Path("configs/vla/gate_layouts") / (
    "warehouse_photo_layout.yaml" if PHOTO_LAYOUT else "warehouse_prisms.yaml"
)
LANDMARKS = (
    (SCENE.parent / json.loads(SCENE.read_text())["composite_asset"])
    .resolve()
    .with_name("landmarks.usdz")
)
MODEL = Path("outputs/models/drone-scene-ft-ben-3ep/checkpoints/step-002208.pt")
VERIFY = STUDY / "verification"
MEDIA = STUDY / "videos-30fps"
PROTOCOL = STUDY / "protocol.json"
WORLD_EYE = (1.2, -6.8, 5.2)
WORLD_TARGET = (0, 0.16, 1.05)
WIDE_WORLD_TASK = "gate_2_right_to_dinosaur"


def world_focal_px(wide: bool) -> float:
    # The matched right-gate-to-dinosaur pair needs additional foreground clearance.
    return 500.0 if PHOTO_LAYOUT else (530.0 if wide else 590.0)


RADIUS = float(
    np.linalg.norm(
        yaml.safe_load(Path("hardware/archer_b2.yaml").read_text())["physical"][
            "collision_envelope_m"
        ]
    )
    / 2
)


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def scene() -> Scene:
    return Scene.read(SCENE, LAYOUT)


def geometry() -> Geometry:
    return Geometry.from_scene(scene())


def setup() -> None:
    from pxr import Usd

    sc = scene()
    geo = Geometry.from_scene(sc)
    VERIFY.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    assert sc.gates is not None
    dump_json(VERIFY / "gates.json", sc.gate_report)
    assert len(sc.gate_report["lighting"]) == 3
    objects = []
    portals = []
    for g, info in zip(sc.gates.gates, sc.gate_report["instances"], strict=True):
        lo, hi = np.array(info["world_bounds_m"])
        # The map uses depth, width and height in the passage-aligned object frame.
        size = np.ptp(sc.gate_report["asset"]["local_bounds_m"], axis=0)
        extent = size[[1, 2, 0]] if g.wide else size[[1, 0, 2]]
        objects.append(
            {
                "id": g.id,
                "label": "pvc_gate",
                "position": ((lo + hi) / 2).tolist(),
                "extent": extent.tolist(),
                "yaw": np.pi / 2 + np.deg2rad(g.yaw_deg),
            }
        )
    stage = Usd.Stage.CreateInMemory()
    sc.compose_geometry(stage)
    for o in sc.settings["objects"]:
        key = o["name"]
        lo, hi = bounds(
            np.vstack(
                list(colliders(stage.GetPrimAtPath("/World/Objects/" + key)).values())
            )
        )
        objects.append(
            {
                "id": key,
                "label": key,
                "position": ((lo + hi) / 2).tolist(),
                "extent": (hi - lo).tolist(),
                "yaw": None,
            }
        )
    mat = read(VERIFY / "mat-observations.json") if BLUE_MAT else {}
    trials = []

    def add(
        task: str,
        instruction: str,
        start: list[float],
        budget: int,
        opening: str = "",
        target: str = "",
        pitch: int = 0,
    ) -> None:
        if BLUE_MAT:
            xy = mat["offset_xy_m" if task.startswith("offset_") else "launch_xy_m"]
            start = [*xy, *start[2:]]
        assert geo.clear(np.array(start[:3]), np.array(start[:3]), RADIUS), task
        trials.append(
            {
                "task": task,
                "instruction": instruction,
                "start": start,
                "budget_s": budget,
                "pitch": pitch,
                "seed": 43,
                "opening": opening,
                "target": target,
            }
        )

    add(
        "approach_dog",
        "Approach the dog and observe it.",
        [0.39, 0.85, 0.76, 0.66] if PHOTO_LAYOUT else [-0.22, 1.48, 0.72, 0.13],
        28,
        target="dog",
    )
    add(
        "observe_above",
        "Look at the dog from above.",
        [0.68, 0.99, 1.68, 0.72] if PHOTO_LAYOUT else [0.40, 1.44, 1.65, 0.20],
        28,
        target="dog",
        pitch=-30,
    )
    add(
        "find_dog",
        "Start facing away, turn to find the dog, and observe it.",
        [0.55, 0.93, 0.88, -2.52] if PHOTO_LAYOUT else [0.05, 1.3, 0.80, -2.85],
        36,
        target="dog",
    )
    for a in geo.data["apertures"]:
        gate = a["gate"]
        opening = a["opening"]
        key = f"gate_{gate}_{opening}"
        center = np.array(a["center"])
        axis = np.asarray(a["rotation"])[:, 1]
        yaw = float(np.arctan2(axis[1], axis[0]))
        left = np.array([-axis[1], axis[0], 0.0])
        approach = 1.29 if PHOTO_LAYOUT else 1.42
        portals.append(
            {
                "id": f"gate_{gate}.{opening}_opening",
                "object_id": f"gate_{gate}",
                "center": a["center"],
                "yaw": yaw,
                "width_m": 2 * a["half"][0],
                "height_m": 2 * a["half"][2],
            }
        )
        start = [*(center - approach * axis), yaw]
        instruction = f"Fly through the {opening} opening of gate {gate}"
        add(key, instruction + ".", start, 36, key)
        spec = [
            {"id": "pass", "gate": gate, "opening": opening, "direction": "forward"}
        ]
        # The right opening faces the dog. Stop past the rear frame with room to brake.
        exit_offset = (
            1.12 if PHOTO_LAYOUT else (1.08 if key == "gate_2_right" else 1.22)
        )
        track = np.array(
            [
                [*(center + offset * axis), yaw]
                for offset in np.linspace(-approach, exit_offset, 25)
            ]
        )
        assert len(geo.score(track[:, :3], np.arange(len(track)), spec, RADIUS)) == 1
        dump_json(
            VERIFY / (key + ".json"),
            {"step_s": 0.5, "world_xyz_yaw": track.tolist(), "expected_passages": spec},
        )
        if opening in ("lower", "upper", "right"):
            target = "dog" if opening == "lower" else "dinosaur"
            add(
                key + "_to_" + target,
                instruction + "; then look at the " + target + ".",
                start,
                52,
                key,
                target,
            )
        if opening == "lower":
            add(
                "offset_gate_1_lower_to_dog",
                instruction + "; then look at the dog.",
                [
                    *(np.asarray(start[:3]) + (0.38 if PHOTO_LAYOUT else -0.42) * left),
                    yaw + 0.17,
                ],
                56,
                key,
                "dog",
            )
    graph = {
        "schema": "object_affordance_graph_v1",
        "stamp": 0,
        "objects": objects,
        "portals": portals,
        "relations": [],
    }
    dump_json(STUDY / "scene_graph.json", graph)
    dump_json(
        STUDY / "release.json",
        {
            "world_frame": "warehouse_night_2_world",
            "scene_graph": "scene_graph.json",
            "files": {"scene_graph.json": digest(STUDY / "scene_graph.json")},
            "horizons_s": [0.5, 1, 1.5],
            "provenance": {
                "hardware_sha256": digest(Path("hardware/archer_b2.yaml")),
                "scene_sha256": digest(SCENE),
                "layout_sha256": digest(LAYOUT),
                "composite_sha256": digest(sc.composite),
            },
        },
    )
    dump_json(PROTOCOL, trials)
    assert len(trials) == 11


def launch(
    t: dict, model: str, folder: Path, extra: list[str], port_offset: int = 5790
) -> dict:
    if not (folder / "report.json").exists():
        assert not folder.exists(), folder
        folder.parent.mkdir(parents=True, exist_ok=True)
        with folder.with_suffix(".log").open("w") as log:
            subprocess.run(
                [
                    "scripts/run_vla_inference.sh",
                    "isaac",
                    "--backend",
                    model,
                    "--mode",
                    "pause",
                    "--min-query-period",
                    "3.2",
                    "--scene",
                    str(SCENE),
                    "--gate-layout",
                    str(LAYOUT),
                    "--release",
                    str(STUDY),
                    "--start",
                    *[str(v) for v in t["start"]],
                    "--seed",
                    str(t["seed"]),
                    "--camera-pitch",
                    str(t["pitch"]),
                    "--duration",
                    str(t["budget_s"]),
                    "--instruction",
                    t["instruction"],
                    "--port-offset",
                    str(port_offset),
                    "--timeout",
                    "75",
                    "--output",
                    str(folder),
                    *extra,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
    r = read(folder / "report.json")
    print(model, t["task"], r.get("reason", r.get("error")), flush=True)
    assert r.get("reason") in (
        "duration",
        "contact or clearance violation",
        "recording complete",
    ), r
    assert r["backend"] == model and r["disarmed"] and r["requests"] > 0
    return r


def controls() -> None:
    geo = geometry()
    proof = {}
    for t in read(PROTOCOL):
        if t["task"] != t["opening"]:
            continue
        fixture_dir = VERIFY / "references" if BLUE_MAT else VERIFY
        fixture = fixture_dir / (t["task"] + ".json")
        folder = ROOT / "control" / t["task"]
        r = launch(t, "recorded", folder, ["--recording", str(fixture)])
        tr = read(folder / "trace.json")
        proof[t["task"]] = geo.score(
            np.array([k["p"] for k in tr]),
            np.array([k["t"] for k in tr]),
            read(fixture)["expected_passages"],
            RADIUS,
        )
        assert len(proof[t["task"]]) == 1 and r["execution_passed"]
    assert len(proof) == 4
    dump_json(VERIFY / "control_passages.json", proof)


def camera_work(view: str, stills: bool, completed_only: bool, wide: bool) -> None:
    trials = read(PROTOCOL)
    pending: list[Flight] = []
    if not stills:
        for trial in trials:
            if view == "world" and (trial["task"] == WIDE_WORLD_TASK) != wide:
                continue
            for backend in NAMES:
                folder = ROOT / backend / trial["task"]
                if completed_only and not (folder / "report.json").is_file():
                    continue
                run = flight(trial, backend)
                if not run.source(view).is_file():
                    pending.append(run)
        if not pending:
            return
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True, device="cpu").app
    try:
        place, capture = course_renderer(
            view, scene(), LANDMARKS, WORLD_EYE, WORLD_TARGET, world_focal_px(wide)
        )
        if not stills:
            for run in pending:
                source_video(run, view, place, capture)
        else:
            for t in trials:
                pose = np.eye(4)
                pose[:3, 3] = t["start"][:3]
                pose[:3, :3] = Rotation.from_euler("z", t["start"][3]).as_matrix()
                if view == "first-person":
                    pose[:3, :3] = (
                        pose[:3, :3]
                        @ Rotation.from_euler(
                            "y", -t["pitch"], degrees=True
                        ).as_matrix()
                        @ OPTICAL_TO_RIG
                        @ np.diag([1, -1, -1])
                    )
                place(pose)
                for _ in range(16):
                    rgb = capture()
                assert rgb.shape == (360, 640, 3) and rgb.std() > 10
                assert cv2.imwrite(
                    str(VERIFY / (view + "-" + t["task"] + ".jpg")),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                )
                if view == "world":
                    break
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)


def flight(t: dict, model: str) -> Flight:
    folder = ROOT / model / t["task"]
    return Flight.from_trace(
        model, t, read(folder / "trace.json"), read(folder / "report.json"), MEDIA
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=["setup", "controls", "stills", "fly", "render", "combine"]
    )
    p.add_argument("choice", nargs="?", default="")
    p.add_argument(
        "--completed-only",
        action="store_true",
        help="Render available finished flights and skip pending starts",
    )
    p.add_argument(
        "--wide",
        action="store_true",
        help="Use the matched wide overhead framing group",
    )
    p.add_argument("--worker-index", type=int, default=0)
    p.add_argument(
        "--worker-count",
        type=int,
        default=1,
        help="Partition independent flights across isolated firmware ports",
    )
    a = p.parse_args()
    assert 0 <= a.worker_index < a.worker_count
    if a.action == "setup":
        setup()
    elif a.action == "controls":
        controls()
    elif a.action in ("stills", "render"):
        assert a.choice in ("world", "first-person")
        camera_work(a.choice, a.action == "stills", a.completed_only, a.wide)
    elif a.action == "fly":
        assert len(read(VERIFY / "control_passages.json")) == 4
        trials = read(PROTOCOL)
        assert all(
            (VERIFY / ("first-person-" + t["task"] + ".jpg")).is_file() for t in trials
        )
        assert (VERIFY / ("world-" + trials[0]["task"] + ".jpg")).is_file()
        assert a.choice in NAMES
        for t in trials[a.worker_index :: a.worker_count]:
            launch(
                t,
                a.choice,
                ROOT / a.choice / t["task"],
                ["--checkpoint", str(MODEL)]
                if a.choice == "openvla"
                else ["--model", "gpt-6.2-astra", "--codex-prompt", "calibrated"],
                5790 + 30 * a.worker_index,
            )
    else:
        for t in read(PROTOCOL):
            make_group(flight(t, "openvla"), flight(t, "codex"))


if __name__ == "__main__":
    main()
