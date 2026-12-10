"""Check the new scene against the reconstruction export and its archived camera routes."""

import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Sdf

from docs.vla.evidence.warehouse_prisms.course import LANDMARKS, VERIFY, read, scene
from drone_vla.synthetic_recording import digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reconstruction_outputs", type=Path)
    parser.add_argument("saved_routes", type=Path)
    args = parser.parse_args()
    source = args.reconstruction_outputs
    course = scene()
    full, stripped = (
        read(course.composite.with_suffix(".json")),
        read(LANDMARKS.with_suffix(".json")),
    )
    assert full["sources"][1:] == stripped["sources"]
    assert (
        digest(source / "warehouse_night_2_3dgut_mcmc_1m/ply/point_cloud_29999.ply")
        == full["sources"][0]["sha256"]
    )
    layers = [
        Sdf.Layer.FindOrOpen(str(path))
        for path in (
            source / "isaac_sim/warehouse_night_2_sim.usd",
            course.assets / "nighttime_walk_sim.usd",
        )
    ]
    assert (
        layers[0].customLayerData["renderSettings"]
        == layers[1].customLayerData["renderSettings"]
    )
    transform = np.array(course.settings["world_from_splat"])
    routes = {}
    for path in sorted(args.saved_routes.glob("*/camera_to_splat.npy")):
        cameras = np.load(path)
        xyz = np.loadtxt(path.parent / "trajectory.csv", delimiter=",", skiprows=1)[
            :, 2:5
        ]
        error = np.linalg.norm(
            cameras[:, :3, 3] @ transform[:3, :3].T + transform[:3, 3] - xyz, axis=1
        )
        assert error.max() < 1e-5
        routes[path.parent.name] = {
            "frames": len(xyz),
            "max_position_discrepancy_m": float(error.max()),
        }
    assert set(routes) == {"diagonal_sweep", "figure_eight", "inward_orbit"}
    lights = read(VERIFY / "gates.json")["lighting"]
    assert [light["intensity"] for light in lights] == [850, 8000, 8000]
    for index, light in enumerate(lights):
        assert (
            np.allclose(light["color"], [1, 0.99, 0.97])
            and not light["visible_in_primary_ray"]
        )
        assert light["illuminated_paths"] == light["shadow_casting_paths"]
        assert len(light["illuminated_paths"]) == (1 if index else 2)
        assert light["shadows_enabled"] == bool(index)
        if index:
            assert light["width_m"] == light["height_m"] == 1.5
            assert np.allclose(np.array(light["world_from_light"])[:3, :3], np.eye(3))
    result = {
        "calibration_reference": "Warehouse Night 2 camera-to-splat matrices and metric trajectory CSVs",
        "routes": routes,
        "perimeter_fit_rms_m": course.settings["alignment"]["net_edge_fit_rms_m"],
        "reconstruction_ply_matches_source": True,
        "render_settings_match_warehouse_source": True,
        "full_and_world_shared_landmarks": True,
        "gaussians_by_asset": {
            Path(s["path"]).stem: s["count"] for s in full["sources"]
        },
        "verified_gate_lights": [light["prim_path"] for light in lights],
    }
    (VERIFY / "scene-audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
