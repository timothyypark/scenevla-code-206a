"""Offline COLMAP reconstruction of a calibrated real MCAP camera sequence.

Preserve original stamps and compressed-image hashes, fix recorded intrinsics,
and retain every reconstruction component. Metric survey alignment is separate.
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hz", type=float, default=2)
    parser.add_argument("--mapping-seconds", type=int, default=1200)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "source.py").write_text(Path(__file__).read_text())
    images = args.output / "images"
    images.mkdir()
    data = json.loads(args.observations.read_text())
    assert data["camera_info_supports_pnp"] and 0 < args.hz <= 10
    source = Path(data["source"])
    camera = np.array(data["camera_matrix_from_recorded_camera_info"])
    distortion = np.array(data["distortion_from_recorded_camera_info"])
    assert len(distortion) == 5 and distortion[-1] == 0
    params = [
        camera[0, 0] / 2,
        camera[1, 1] / 2,
        camera[0, 2] / 2,
        camera[1, 2] / 2,
        *distortion[:4],
    ]
    manifest = {
        "declared_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "source_sha256_from_integrity_audit": data[
            "source_sha256_from_full_integrity_audit"
        ],
        "observation_sha256": hashlib.sha256(
            args.observations.read_bytes()
        ).hexdigest(),
        "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "pycolmap": pycolmap.__version__,
        "cuda_available": pycolmap.has_cuda,
        "sampling_hz": args.hz,
        "additional_images": "All original sampled GateNet audit frames included by exact log timestamp.",
        "image_transform": "JPEG decode grayscale, one cv2.pyrDown to 960x540, lossless PNG. Recorded focal lengths/principal point divided by two; distortion unchanged.",
        "camera_model": "OPENCV",
        "camera_params_fixed": params,
        "matching": "RootSIFT max_num_features configured to 2048 (orientation/scale selection can emit more descriptors), official sequential matching overlap10 with quadratic overlap, geometric verification enabled. No vocabulary-tree loop retrieval.",
        "mapping_limit_s": args.mapping_seconds,
        "scope": "Offline image geometry only. Scale and world alignment remain unknown until surveyed-map fitting; registration and pixel residuals are not independent trajectory truth.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    selected = {row["log_time_ns"]: row for row in data["rows"] if "log_time_ns" in row}
    cv2.setNumThreads(1)
    rows, last = [], -np.inf
    with source.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for item in reader.iter_decoded_messages(
            topics=["/arducam/image_raw/compressed"]
        ):
            msg, stamp = item.decoded_message, item.message.log_time
            header = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if header - last < 1 / args.hz and stamp not in selected:
                continue
            compressed = bytes(msg.data)
            digest = hashlib.sha256(compressed).hexdigest()
            if stamp in selected:
                assert digest == selected[stamp]["compressed_sha256"]
            gray = cv2.imdecode(
                np.frombuffer(compressed, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
            )
            assert gray is not None and gray.shape == (1080, 1920)
            pixels = cv2.pyrDown(gray)
            name = f"{stamp:020d}.png"
            assert cv2.imwrite(str(images / name), pixels)
            rows.append(
                {
                    "name": name,
                    "header_stamp_s": header,
                    "log_time_ns": stamp,
                    "compressed_sha256": digest,
                    "gate_audit_sample": selected[stamp]["sample"]
                    if stamp in selected
                    else None,
                }
            )
            if header - last >= 1 / args.hz:
                last = header
    assert sum(row["gate_audit_sample"] is not None for row in rows) == len(selected)
    (args.output / "images.json").write_text(json.dumps(rows, indent=2) + "\n")
    database = args.output / "database.db"
    started = time.monotonic()
    pycolmap.extract_features(
        database,
        images,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=pycolmap.ImageReaderOptions(
            {
                "camera_model": "OPENCV",
                "camera_params": ",".join(map(str, params)),
            }
        ),
        extraction_options=pycolmap.FeatureExtractionOptions(
            {"num_threads": 2, "sift": {"max_num_features": 2048}}
        ),
        device=pycolmap.Device.cpu,
    )
    extracted = time.monotonic()
    pycolmap.match_sequential(
        database,
        matching_options=pycolmap.FeatureMatchingOptions({"num_threads": 2}),
        pairing_options=pycolmap.SequentialPairingOptions(
            {"overlap": 10, "quadratic_overlap": True, "num_threads": 2}
        ),
        device=pycolmap.Device.cpu,
    )
    matched = time.monotonic()
    models = pycolmap.incremental_mapping(
        database,
        images,
        args.output / "models",
        options=pycolmap.IncrementalPipelineOptions(
            {
                "num_threads": 2,
                "random_seed": 20260920,
                "max_num_models": 8,
                "ba_refine_focal_length": False,
                "ba_refine_principal_point": False,
                "ba_refine_extra_params": False,
                "max_runtime_seconds": args.mapping_seconds,
                "mapper": {
                    "abs_pose_refine_focal_length": False,
                    "abs_pose_refine_extra_params": False,
                    "num_threads": 2,
                    "random_seed": 20260920,
                },
            }
        ),
    )
    components = []
    for identifier, reconstruction in models.items():
        poses = []
        for image in reconstruction.images.values():
            if not image.has_pose:
                continue
            transform = image.cam_from_world()
            poses.append(
                {
                    "name": image.name,
                    "camera_position_reconstruction": image.projection_center().tolist(),
                    "rotation_camera_reconstruction": transform.rotation.matrix().tolist(),
                    "translation_camera_reconstruction": transform.translation.tolist(),
                }
            )
        components.append(
            {
                "component": identifier,
                "registered_images": reconstruction.num_reg_images(),
                "points3D": reconstruction.num_points3D(),
                "mean_reprojection_error_px": reconstruction.compute_mean_reprojection_error(),
                "poses": poses,
            }
        )
    report = {
        "input_images": len(rows),
        "feature_wall_s": extracted - started,
        "matching_wall_s": matched - extracted,
        "mapping_wall_s": time.monotonic() - matched,
        "components": components,
        "scope": manifest["scope"],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({k: v for k, v in report.items() if k != "components"}), flush=True
    )


if __name__ == "__main__":
    main()
