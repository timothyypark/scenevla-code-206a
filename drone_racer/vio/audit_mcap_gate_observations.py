"""Measure existing GateNet/PnP observation availability on complete real MCAPs.

No gate identities, world trajectory or localization accuracy are inferred.
Both planar pose hypotheses are retained; reprojection is a consistency metric.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from PIL import Image, ImageDraw

from drone_racer.perception.gatenet_live import gatenet_corners


def pose_hypotheses(
    corners: np.ndarray, camera: np.ndarray, distortion: np.ndarray
) -> list[dict]:
    # OpenCV's documented IPPE_SQUARE order; gate opening is 1.5 m square.
    objects = np.array(
        [[-0.75, 0.75, 0], [0.75, 0.75, 0], [0.75, -0.75, 0], [-0.75, -0.75, 0]],
        dtype=np.float64,
    )
    result = cv2.solvePnPGeneric(
        objects,
        corners.astype(np.float64),
        camera,
        distortion,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    hypotheses = []
    for rotation, translation in zip(result[1], result[2]):
        matrix = cv2.Rodrigues(rotation)[0]
        depths = (objects @ matrix.T + translation.reshape(3))[:, 2]
        if not np.isfinite(depths).all() or (depths <= 0).any():
            continue
        projected = cv2.projectPoints(
            objects, rotation, translation, camera, distortion
        )[0].reshape(4, 2)
        error = float(np.sqrt(np.square(projected - corners).sum(1).mean()))
        hypotheses.append(
            {
                "rotation_vector": rotation.flatten().tolist(),
                "center_camera_m": translation.flatten().tolist(),
                "reprojection_rms_px": error,
            }
        )
    return sorted(hypotheses, key=lambda row: row["reprojection_rms_px"])


def audit(audit_path: Path, model: Path, output: Path, frames: int) -> dict:
    source = json.loads(audit_path.read_text())
    assert source["complete"] and not source["quarantined"]
    path = Path(source["source"])
    assert path.stat().st_size == source["size_bytes"]
    info = source["topics"]["/arducam/camera_info"]["values"]
    distortion_keys = sorted(
        (key for key in info if key.startswith("d[")), key=lambda key: int(key[2:-1])
    )
    keys = [f"k[{i}]" for i in range(9)] + distortion_keys
    assert all(info[key]["min"] == info[key]["max"] for key in keys), (
        "changing calibration needs per-frame lookup"
    )
    camera = np.array([info[key]["min"] for key in keys[:9]]).reshape(3, 3)
    distortion = np.array([info[key]["min"] for key in keys[9:]])
    network = cv2.dnn.readNetFromONNX(str(model))
    rows, examples = [], []
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        camera_info = next(
            reader.iter_decoded_messages(topics=["/arducam/camera_info"])
        ).decoded_message
        calibrated = bool(
            camera[0, 0] > 0
            and camera[1, 1] > 0
            and len(distortion) in {4, 5, 8, 12, 14}
            and camera_info.distortion_model in {"plumb_bob", "rational_polynomial"}
        )
        summary = reader.get_summary()
        assert summary is not None and summary.statistics is not None
        stats = summary.statistics
        for index, fraction in enumerate(np.linspace(0.08, 0.92, frames)):
            stamp = int(
                stats.message_start_time
                + fraction * (stats.message_end_time - stats.message_start_time)
            )
            message = next(
                reader.iter_decoded_messages(
                    topics=["/arducam/image_raw/compressed"], start_time=stamp
                ),
                None,
            )
            if message is None:
                rows.append({"sample": index, "missing_image": True})
                continue
            compressed = bytes(message.decoded_message.data)
            bgr = cv2.imdecode(
                np.frombuffer(compressed, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            assert bgr is not None
            height, width = bgr.shape[:2]
            if calibrated:
                assert width == info["width"]["min"] and height == info["height"]["min"]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pixels = cv2.resize(rgb.astype(np.float32) / 255, (384, 384))
            network.setInput(pixels.transpose(2, 0, 1)[None])
            started = time.monotonic()
            probability = network.forward()[0, 0]
            inference_s = time.monotonic() - started
            assert probability.shape == (384, 384) and np.isfinite(probability).all()
            mask = probability > 0.5
            quads = gatenet_corners(mask, min_area=40, refine=True)
            candidates = []
            for quad in quads:
                corners = quad * np.array([width / 384, height / 384])
                try:
                    poses = (
                        pose_hypotheses(corners, camera, distortion)
                        if calibrated
                        else []
                    )
                    candidate = {
                        "corners_px": corners.tolist(),
                        "pose_hypotheses": poses,
                        "gate_id": None,
                    }
                except cv2.error as error:
                    candidate = {
                        "corners_px": corners.tolist(),
                        "pose_hypotheses": [],
                        "gate_id": None,
                        "error": str(error),
                    }
                candidates.append(candidate)
                cv2.polylines(
                    rgb, [corners.round().astype(np.int32)], True, (0, 255, 0), 3
                )
            row = {
                "sample": index,
                "log_time_ns": message.message.log_time,
                "header_sec": message.decoded_message.header.stamp.sec,
                "header_nanosec": message.decoded_message.header.stamp.nanosec,
                "compressed_sha256": hashlib.sha256(compressed).hexdigest(),
                "inference_s": inference_s,
                "mean_luminance_0_255": float(
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean()
                ),
                "mask_fraction": float(mask.mean()),
                "candidates": candidates,
            }
            rows.append(row)
            if index % max(1, frames // 12) == 0:
                image = Image.fromarray(rgb)
                image.thumbnail((480, 270))
                examples.append(
                    (
                        image,
                        f"sample {index}: {len(candidates)} candidates, mean gray {row['mean_luminance_0_255']:.1f}",
                    )
                )
    images = [row for row in rows if not row.get("missing_image")]
    poses = [
        p for row in images for c in row["candidates"] for p in c["pose_hypotheses"]
    ]
    report = {
        "source": str(path),
        "source_sha256_from_full_integrity_audit": source["sha256"],
        "integrity_audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "model": str(model),
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "camera_matrix_from_recorded_camera_info": camera.tolist(),
        "distortion_from_recorded_camera_info": distortion.tolist(),
        "distortion_model": camera_info.distortion_model,
        "camera_info_supports_pnp": calibrated,
        "calibration_limit": "Recorded calibration is not an independent calibration-accuracy validation."
        if calibrated
        else "CameraInfo is missing/zero or unsupported. Detector output retained; no metric pose hypotheses computed.",
        "scope": "Camera-relative square-opening pose hypotheses only. Detection availability is not recall; reprojection is not localization accuracy. No gate IDs, world positions, or velocity labels.",
        "sampled_images": len(images),
        "frames_with_candidates": sum(bool(row["candidates"]) for row in images),
        "candidate_openings": sum(len(row["candidates"]) for row in images),
        "positive_depth_pose_hypotheses": len(poses),
        "median_inference_s": float(np.median([row["inference_s"] for row in images])),
        "opencv": cv2.__version__,
        "backend": "OpenCV DNN CPU, original ONNX weights; RGB resized to 384 square, probability threshold 0.5, opening area >=40 pixels",
        "rows": rows,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    panel = Image.new("RGB", (960, 290 * ((len(examples) + 1) // 2)), "white")
    draw = ImageDraw.Draw(panel)
    for index, (image, label) in enumerate(examples):
        x, y = index % 2 * 480, index // 2 * 290
        draw.text((x, y), label, fill="black")
        panel.paste(image, (x, y + 20))
    panel.save(output / "detections.jpg")
    return {key: value for key, value in report.items() if key != "rows"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-json", type=Path, nargs="+", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=120)
    args = parser.parse_args()
    assert args.frames >= 12
    cv2.setNumThreads(1)
    for path in args.audit_json:
        print(
            json.dumps(
                audit(path, args.model, args.output / path.stem, args.frames), indent=2
            ),
            flush=True,
        )
