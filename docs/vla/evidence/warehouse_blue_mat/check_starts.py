"""Register the launch mat and verify that the XY-only benchmark fits its flight budgets."""

import math
from itertools import pairwise

import cv2
import numpy as np
from matplotlib import pyplot as plt

from docs.vla.evidence.warehouse_photo_layout.check_placement import floor_points
from docs.vla.evidence.warehouse_prisms.course import (
    BLUE_MAT,
    PROTOCOL,
    STUDY,
    VERIFY,
    read,
)
from drone_vla.trajectory import dump_json

PARENT = STUDY.parent / "warehouse_photo_layout"


def register_mat(observations: dict) -> tuple[dict, np.ndarray]:
    cameras = read(PARENT / "verification/reference_views.json")
    # IMG_4394 cuts off the near edge. Use its eight floor ties on the gates
    # for a planar registration and the registered side view for the near edge.
    ties = []
    for camera in cameras.values():
        pixels = camera["floor_pixels"]
        ties.append(
            floor_points(pixels["wide_corners"] + pixels["tall_corners"], camera)
        )
    floor = np.median(ties, axis=0)
    pixels = np.asarray(observations["gate_corners_4394"], dtype=np.float32)
    homography, _ = cv2.findHomography(pixels, floor)
    assert homography is not None

    def project(pixels: list) -> np.ndarray:
        return cv2.perspectiveTransform(
            np.asarray([pixels], dtype=np.float32), homography
        )[0]

    marks = {
        name: (
            floor_points([pixel], cameras[name])
            if name in cameras
            else project([pixel])
        )[0]
        for name, pixel in observations["floor_mark_pixels"].items()
    }
    center = np.median(list(marks.values()), axis=0)
    assert max(np.linalg.norm(v - center) for v in marks.values()) < 0.2
    outlines = observations["visible_mat_outline_pixels"]
    front = project(outlines["IMG_4394.JPG"])
    side = floor_points(outlines["IMG_4406.JPG"], observations["side_camera"])
    starts = [observations["launch_xy_m"], observations["offset_xy_m"]]
    margins = [
        cv2.pointPolygonTest(np.asarray(side, dtype=np.float32), (p[0], p[1]), True)
        for p in starts
    ]
    assert min(margins) > 0.15
    tie_errors = np.linalg.norm(
        project(observations["gate_corners_4394"]) - floor, axis=1
    )
    return {
        "floor_mark_xy_m_by_photo": {k: v.tolist() for k, v in marks.items()},
        "median_floor_mark_xy_m": center.tolist(),
        "floor_tie_rms_m": float(np.sqrt(np.mean(tie_errors**2))),
        "visible_mat_floor_polygons_m": [front.tolist(), side.tolist()],
        "launch_point_insets_in_side_view_m": margins,
    }, np.array(starts)


def plot_map(registration: dict, starts: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    for i, outline in enumerate(registration["visible_mat_floor_polygons_m"]):
        ax.fill(
            *np.array(outline).T,
            color="#2779ad",
            alpha=0.24,
            label="Mat visible in reference photos" if not i else None,
        )
    for obj in read(STUDY / "scene_graph.json")["objects"]:
        xy = np.array(obj["position"][:2])
        if obj["id"].startswith("gate"):
            yaw = obj["yaw"]
            normal = np.array([np.cos(yaw), np.sin(yaw)])
            width = np.array([-normal[1], normal[0]])
            depth, span = np.array(obj["extent"][:2]) / 2
            corners = np.array(
                [
                    xy + a * normal * depth + b * width * span
                    for a, b in [(-1, -1), (-1, 1), (1, 1), (1, -1)]
                ]
            )
            ax.fill(*corners.T, color="#ceac70", alpha=0.35)
            label = "Tall gate" if obj["id"] == "gate_1" else "Wide gate"
        else:
            label = obj["id"].split("_")[-1].title()
            ax.scatter(*xy, color="#71604c")
        ax.annotate(label, (xy[0], xy[1]), ha="center", va="bottom")
    for p, label, offset in zip(
        starts, ["Standard start", "Offset start"], [(12, -22), (-15, 8)], strict=True
    ):
        ax.scatter(*p, color="#0a3152", zorder=5)
        ax.annotate(
            label,
            p,
            xytext=offset,
            textcoords="offset points",
            ha="left" if offset[0] > 0 else "right",
        )
    ax.scatter(
        *registration["median_floor_mark_xy_m"],
        marker="+",
        s=65,
        color="#0a3152",
        label="Photographed mark on mat",
    )
    ax.set(
        xlabel="Warehouse x (m)",
        ylabel="Warehouse y (m)",
        title="Blue-mat launch positions",
        aspect="equal",
        xlim=(-2.82, 2.82),
        ylim=(-2.48, 2.48),
    )
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.17)
    fig.savefig(VERIFY / "launch-map.png", dpi=150)
    plt.close(fig)


def main() -> None:
    assert BLUE_MAT
    observations = read(VERIFY / "mat-observations.json")
    registration, starts = register_mat(observations)
    assert read(STUDY / "scene_graph.json") == read(PARENT / "scene_graph.json")
    assert read(STUDY / "release.json") == read(PARENT / "release.json")
    plot_map(registration, starts)
    routes = read(VERIFY / "task_routes.json")
    reference_dir = VERIFY / "references"
    reference_dir.mkdir(exist_ok=True)
    proof = {}
    for trial, old in zip(read(PROTOCOL), read(PARENT / "protocol.json"), strict=True):
        assert trial | {"start": old["start"]} == old
        assert trial["start"][2:] == old["start"][2:]
        assert np.array_equal(
            trial["start"][:2], starts[int(trial["task"].startswith("offset_"))]
        )
        route = routes[trial["task"]]
        yaw = trial["start"][3]
        poses = np.array([[*p, yaw] for p in route["route_xyz_m"]])
        if trial["target"]:
            poses[-1, 3] += np.angle(np.exp(1j * (route["final_yaw_rad"] - yaw)))
        track = [poses[0].tolist()]
        for a, b in pairwise(poses):
            # Each row respects the calibrated prompt's 15 cm and 0.15 rad limits.
            intervals = max(
                1,
                math.ceil(max(np.linalg.norm(b[:3] - a[:3]), abs(b[3] - a[3])) / 0.15),
            )
            track.extend(np.linspace(a, b, intervals + 1)[1:].tolist())
        blocks = math.ceil((len(track) - 1) / 3)
        finish_s = 1.0 + (blocks - 1) * 3.2 + 3.0 + 1.0
        assert finish_s <= trial["budget_s"], (trial["task"], finish_s)
        proof[trial["task"]] = {
            "reference_complete_with_settle_s": round(finish_s, 2),
            "budget_s": trial["budget_s"],
        }
        expected = (
            read(VERIFY / (trial["opening"] + ".json"))["expected_passages"]
            if trial["opening"]
            else []
        )
        dump_json(
            reference_dir / (trial["task"] + ".json"),
            {"step_s": 0.5, "world_xyz_yaw": track, "expected_passages": expected},
        )
    dump_json(VERIFY / "launch-audit.json", registration | {"task_budgets": proof})


if __name__ == "__main__":
    main()
