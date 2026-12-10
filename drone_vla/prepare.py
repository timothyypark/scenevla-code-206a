"""Bake the three existing Gaussian assets into one Isaac 5.1 NuRec volume."""

import argparse
import importlib
import json
import os
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from drone_vla.scene import Scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene", type=Path, default=Path("configs/vla/nighttime_net.json")
    )
    parser.add_argument(
        "--output", type=Path, help="Override output for a rebuild comparison"
    )
    parser.add_argument(
        "--objects-only",
        action="store_true",
        help="Bake just the dog and dinosaur for world-view replays",
    )
    args = parser.parse_args()
    scene = Scene.read(args.scene)
    exporter: Any = importlib.import_module("threedgrut.export.usd.nurec.exporter")
    importer: Any = importlib.import_module("threedgrut.export.importers")
    adapter: Any = importlib.import_module("threedgrut.export.adapter")
    partition: Any = importlib.import_module("threedgrut.export.partition")
    accessor: Any = importlib.import_module("threedgrut.export.accessor")
    sources = []
    attributes = []
    objects = {}
    names = [obj["name"] for obj in scene.settings["objects"]]
    if args.objects_only:
        assert args.output and args.output.resolve() != scene.composite
    else:
        names.insert(0, "nighttime_walk")
    for name in names:
        path = scene.assets.parent / "inputs" / f"{name}.ply"
        if name == "nighttime_walk":
            if "environment_ply" in scene.settings:
                path = (scene.path.parent / scene.settings["environment_ply"]).resolve()
            transform = np.asarray(scene.settings["world_from_splat"])
        attrs, caps = importer.PLYImporter(max_sh_degree=3).load(path)
        if name != "nighttime_walk":
            obj = next(obj for obj in scene.settings["objects"] if obj["name"] == name)
            metadata = json.loads((scene.assets / f"{name}.json").read_text())
            training_to_asset = np.asarray(metadata["training_to_asset"])
            points = (
                attrs.positions @ training_to_asset[:3, :3].T + training_to_asset[:3, 3]
            )
            hull = points[ConvexHull(points).vertices]
            distances = cdist(hull, hull)
            ends = np.unravel_index(np.argmax(distances), distances.shape)
            span = float(distances[ends])
            scale = obj["max_span_m"] / span
            bounds = np.array([points.min(axis=0), points.max(axis=0)])
            placement = np.eye(4)
            placement[:3, :3] = (
                Rotation.from_euler("z", obj["yaw_deg"], degrees=True).as_matrix()
                * scale
            )
            center = np.r_[(bounds[0, :2] + bounds[1, :2]) / 2, bounds[0, 2]]
            placement[:3, 3] = obj["position_m"] - placement[:3, :3] @ center
            transform = placement @ training_to_asset
            objects[name] = {
                "world_from_asset": placement.tolist(),
                "scale": scale,
                "source_max_span": span,
                "max_span_m": span * scale,
                "axis_extents_m": ((bounds[1] - bounds[0]) * scale).tolist(),
                "span_endpoints_asset": hull[list(ends)].tolist(),
                "measurement": "Maximum pairwise distance between retained Gaussian centers in 3D; Gaussian tails are not hard surfaces",
            }
        attrs = partition.apply_frame_to_attributes(attrs, transform, caps.sh_degree)
        # The upstream helper rotates SH/orientations but intentionally leaves scales alone.
        attrs.scales = attrs.scales + np.log(np.linalg.norm(transform[:3, 0]))
        attributes.append(attrs)
        sources.append(
            {
                "path": os.path.relpath(path, scene.assets.parent),
                "sha256": sha256(path.read_bytes()).hexdigest(),
                "world_from_training": transform.tolist(),
                "count": attrs.num_gaussians,
            }
        )
    combined = accessor.GaussianAttributes(
        **{
            field.name: np.concatenate(
                [getattr(attrs, field.name) for attrs in attributes]
            )
            for field in fields(attributes[0])
        }
    )
    output = args.output.resolve() if args.output else scene.composite
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name("building.usdz")
    exporter.NuRecExporter(export_cameras=False, export_post_processing=False).export(
        adapter.AttributesExportAdapter(combined, caps, is_preactivation=True),
        temporary,
        apply_coordinate_transform=False,
    )
    if output.exists():
        # Git LFS versions the distributed asset; local rebuild backups stay ignored.
        backup = Path(__file__).resolve().parents[1] / "outputs/splat_asset_backups"
        backup.mkdir(parents=True, exist_ok=True)
        previous = (
            backup
            / f"{output.stem}_{sha256(output.read_bytes()).hexdigest()[:16]}.usdz"
        )
        output.replace(previous)
        output.with_suffix(".json").replace(previous.with_suffix(".json"))
    temporary.replace(output)
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "scene_config_sha256": sha256(scene.path.read_bytes()).hexdigest(),
                "preparation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "export_environment_lock_sha256": sha256(
                    (
                        Path(__file__).resolve().parents[1]
                        / "tools/splat_export/uv.lock"
                    ).read_bytes()
                ).hexdigest(),
                "exporter_commit": "bb203b1fa990e044412396483d4dbc1f3164ae02",
                "sources": sources,
                "objects": objects,
                "gaussians": combined.num_gaussians,
                "sha256": sha256(output.read_bytes()).hexdigest(),
                "method": "Similarity transforms baked into centers, scales, orientations and SH; no retraining",
            },
            indent=2,
        )
    )
    print(output)


if __name__ == "__main__":
    main()
