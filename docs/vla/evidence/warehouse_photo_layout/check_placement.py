"""Reproject measured floor pixels and compare the two warehouse simulator releases."""

import json
from pathlib import Path

import cv2
import numpy as np
import yaml

STUDY = Path(__file__).resolve().parent
VERIFY = STUDY / "verification"
ROOT = STUDY.parents[3]


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def floor_points(pixels: list, view: dict) -> np.ndarray:
    """Invert the localized radial camera and intersect its rays with world Z=0."""
    f, cx, cy, k = view["K"]
    camera = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    points = cv2.undistortPoints(
        np.array(pixels, dtype=float).reshape(-1, 1, 2), camera, np.array([k, 0, 0, 0])
    ).reshape(-1, 2)
    pose = np.array(view["matrix"])
    origin = -pose[:, :3].T @ pose[:, 3]
    rays = np.c_[points, np.ones(len(points))] @ pose[:, :3]
    assert np.all(rays[:, 2] < 0)
    return (origin - origin[2] * rays / rays[:, 2:])[:, :2]


def main() -> None:
    old, new = [
        load(ROOT / f"configs/vla/{s}.json")
        for s in ("warehouse_night_2", "warehouse_night_2_photo")
    ]
    for key in old.keys() | new.keys():
        if key not in {"objects", "composite_asset"}:
            assert old[key] == new[key], key
    for a, b in zip(old["objects"], new["objects"], strict=True):
        assert a.keys() == b.keys()
        assert all(a[k] == b[k] for k in a if k not in {"position_m", "yaw_deg"})
    layouts = [
        yaml.safe_load((ROOT / f"configs/vla/gate_layouts/{s}.yaml").read_text())
        for s in ("warehouse_prisms", "warehouse_photo_layout")
    ]
    assert {k: v for k, v in layouts[0].items() if k != "gates"} == {
        k: v for k, v in layouts[1].items() if k != "gates"
    }
    for a, b in zip(layouts[0]["gates"], layouts[1]["gates"], strict=True):
        assert a.keys() == b.keys()
        assert all(a[k] == b[k] for k in a if k not in {"position_m", "yaw_deg"})
    base = ROOT / "assets/splats/warehouse_night_2/runtime"
    original, current, stripped = [
        load(base / p)
        for p in (
            "course.json",
            "photo_layout/course.json",
            "photo_layout/landmarks.json",
        )
    ]
    assert original["sources"][0] == current["sources"][0]
    assert current["sources"][1:] == stripped["sources"]
    for a, b in zip(original["sources"], current["sources"], strict=True):
        assert (a["sha256"], a["count"]) == (b["sha256"], b["count"])
        # Only translation in the floor plane and a rotation about Z may differ.
        motion = np.array(b["world_from_training"]) @ np.linalg.inv(
            a["world_from_training"]
        )
        rot = motion[:3, :3]
        assert np.allclose(rot.T @ rot, np.eye(3)) and np.isclose(np.linalg.det(rot), 1)
        assert np.allclose(motion[2], [0, 0, 1, 0])
    before, after = [
        load(p / "gates.json")
        for p in (STUDY.parent / "warehouse_prisms/verification", VERIFY)
    ]
    assert before["asset"] == after["asset"]
    for previous, placed in zip(before["instances"], after["instances"], strict=True):
        assert previous["materials"] == placed["materials"]
    anchors = {
        g["id"]: np.subtract(g["position_m"], old_gate["position_m"])
        for g, old_gate in zip(layouts[1]["gates"], layouts[0]["gates"], strict=True)
    }
    for previous, placed in zip(before["lighting"], after["lighting"], strict=True):
        assert {k: v for k, v in previous.items() if k != "world_from_light"} == {
            k: v for k, v in placed.items() if k != "world_from_light"
        }
        expected = np.array(previous["world_from_light"], dtype=float)
        expected[:3, 3] += anchors.get(Path(placed["prim_path"]).name, np.zeros(3))
        assert np.allclose(expected, placed["world_from_light"])
    views = load(VERIFY / "reference_views.json")
    centers = {name: [] for name in ("wide", "tall", "dog", "dinosaur")}
    headings = {"wide": [], "tall": []}
    for view in views.values():
        assert view["inliers"] >= 100 and view["median_residual_px"] < 2.5
        for gate, angles in headings.items():
            pts = floor_points(view["floor_pixels"][gate + "_corners"], view)
            centers[gate].append(pts.mean(axis=0))
            width = pts[1] - pts[0]
            angles.append(np.rad2deg(np.arctan2(width[1], width[0])))
        for obj in ("dog", "dinosaur"):
            centers[obj].append(floor_points([view["floor_pixels"][obj]], view)[0])
    deployed = {
        k: np.array(v["position_m"][:2])
        for k, v in zip(
            ("tall", "wide", "dog", "dinosaur"),
            [*layouts[1]["gates"], *new["objects"]],
            strict=True,
        )
    }
    records = {}
    for name, estimates in centers.items():
        median = np.median(estimates, axis=0)
        records[name] = {
            "photo_median_xy_m": median.tolist(),
            "sim_xy_m": deployed[name].tolist(),
            "sim_minus_photo_xy_m": (deployed[name] - median).tolist(),
            "largest_view_deviation_from_median_m": float(
                np.linalg.norm(estimates - median, axis=1).max()
            ),
        }
        if name in headings:
            records[name]["photo_front_edge_yaw_deg"] = float(np.median(headings[name]))
    (VERIFY / "placement_audit.json").write_text(
        json.dumps(
            {
                "asset_centers": records,
                "warehouse_gaussians_identical": True,
                "model_and_asset_scales_identical": True,
                "gate_prims_and_clearance_parameters_identical": True,
                "material_and_gate_relative_light_settings_identical": True,
                "camera_count": len(views),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
