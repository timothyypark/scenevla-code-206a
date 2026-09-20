"""Anchor an offline camera reconstruction to Costa Mesa, withholding odd frames.

Fit one rotation, translation and positive metric scale; retain alternatives.
No gate order, starting location, zero bag pose or closed-loop endpoint is assumed.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from drone_racer.tracks.course import TRACK
from drone_racer.vio.localize_gate_map import map_geometry, match


def camera_pose(
    parameters: np.ndarray, position: np.ndarray, rotation: np.ndarray
) -> np.ndarray:
    world_reconstruction = Rotation.from_rotvec(parameters[:3]).as_matrix()
    camera_world = (world_reconstruction @ rotation).T
    center = np.exp(parameters[6]) * world_reconstruction @ position + parameters[3:6]
    return np.r_[cv2.Rodrigues(camera_world)[0].ravel(), -camera_world @ center]


def evaluate(
    parameters: np.ndarray,
    positions: np.ndarray,
    rotations: np.ndarray,
    frames: list[dict],
    world: np.ndarray,
    camera: np.ndarray,
    distortion: np.ndarray,
    indices: list[int],
) -> list[dict]:
    result = []
    for index in indices:
        observations = np.array(
            [item["corners_px"] for item in frames[index]["candidates"]]
        )
        if not len(observations):
            continue
        pose = camera_pose(parameters, positions[index], rotations[index])
        rows, columns, order, errors = match(
            pose, world, observations, camera, distortion
        )
        result.append(
            {
                "index": index,
                "detections": rows,
                "gates": columns,
                "orders": order,
                "errors": errors,
            }
        )
    return result


def score(rows: list[dict]) -> float:
    return float(np.mean([np.minimum(row["errors"], 50).mean() for row in rows]))


def align(
    positions: np.ndarray,
    rotations: np.ndarray,
    frames: list[dict],
    hypotheses: list[dict],
    world: np.ndarray,
    camera: np.ndarray,
    distortion: np.ndarray,
) -> dict:
    fitting = [index for index, frame in enumerate(frames) if frame["sample"] % 2 == 0]
    withheld = [index for index, frame in enumerate(frames) if frame["sample"] % 2 == 1]
    anchors = []
    for index in fitting:
        for alternative in hypotheses[index]["alternatives"]:
            if alternative["fit_inliers_below_15px"] == 2:
                rotation = (
                    np.array(alternative["rotation_camera_world"]).T
                    @ rotations[index].T
                )
                anchors.append(
                    (index, np.array(alternative["camera_position_world_m"]), rotation)
                )
    seeds = []
    for first, (i, center_a, rotation_a) in enumerate(anchors):
        for j, center_b, rotation_b in anchors[first + 1 :]:
            baseline = positions[j] - positions[i]
            if i == j or np.linalg.norm(baseline) < 1e-4:
                continue
            if np.linalg.norm(
                Rotation.from_matrix(rotation_a @ rotation_b.T).as_rotvec()
            ) > np.deg2rad(10):
                continue
            rotation = (
                Rotation.from_matrix(np.stack([rotation_a, rotation_b]))
                .mean()
                .as_matrix()
            )
            scale = float(
                np.dot(center_b - center_a, rotation @ baseline)
                / np.dot(baseline, baseline)
            )
            if not 1e-4 < scale < 1e4:
                continue
            translation = (
                center_a + center_b - scale * rotation @ (positions[i] + positions[j])
            ) / 2
            candidate = np.r_[
                Rotation.from_matrix(rotation).as_rotvec(), translation, np.log(scale)
            ]
            if any(
                np.linalg.norm(candidate[3:6] - previous[3:6]) < 1
                and abs(candidate[6] - previous[6]) < 0.05
                and np.linalg.norm(
                    Rotation.from_matrix(
                        rotation @ Rotation.from_rotvec(previous[:3]).as_matrix().T
                    ).as_rotvec()
                )
                < 0.05
                for previous in seeds
            ):
                continue
            seeds.append(candidate)
    assert seeds, "No consistent two-frame gate-map anchors in fitting frames"
    ranked = sorted(
        (
            score(
                evaluate(
                    seed,
                    positions,
                    rotations,
                    frames,
                    world,
                    camera,
                    distortion,
                    fitting,
                )
            ),
            index,
        )
        for index, seed in enumerate(seeds)
    )
    fits = []
    for initial_score, seed_index in ranked[:8]:
        parameters = seeds[seed_index].copy()
        for _ in range(4):
            assigned = evaluate(
                parameters,
                positions,
                rotations,
                frames,
                world,
                camera,
                distortion,
                fitting,
            )
            records = []
            for row in assigned:
                for detection, gate, order, error in zip(
                    row["detections"], row["gates"], row["orders"], row["errors"]
                ):
                    if error < 60:
                        records.append(
                            (
                                row["index"],
                                world[gate, order],
                                np.array(
                                    frames[row["index"]]["candidates"][detection][
                                        "corners_px"
                                    ]
                                ),
                            )
                        )

            def residual(values: np.ndarray, records: list[tuple]) -> np.ndarray:
                errors = []
                for index, objects, pixels in records:
                    pose = camera_pose(values, positions[index], rotations[index])
                    prediction = cv2.projectPoints(
                        objects, pose[:3], pose[3:], camera, distortion
                    )[0].reshape(4, 2)
                    errors.extend((prediction - pixels).ravel())
                return np.array(errors)

            if not records:
                break
            parameters = least_squares(
                residual,
                parameters,
                args=(records,),
                loss="soft_l1",
                f_scale=5,
                max_nfev=60,
                bounds=(
                    np.r_[[-np.inf] * 6, np.log(1e-4)],
                    np.r_[[np.inf] * 6, np.log(1e4)],
                ),
            ).x
        fitted = evaluate(
            parameters, positions, rotations, frames, world, camera, distortion, fitting
        )
        fits.append(
            {
                "parameters_rotation_vector_translation_log_scale": parameters.tolist(),
                "initial_capped_rms_px": initial_score,
                "fitting_capped_rms_px": score(fitted),
            }
        )
        print(json.dumps(fits[-1]), flush=True)
    fits.sort(key=lambda row: row["fitting_capped_rms_px"])
    selected = np.array(fits[0]["parameters_rotation_vector_translation_log_scale"])
    metrics = {}
    for role, indices in [("fit_even", fitting), ("withheld_odd", withheld)]:
        rows = evaluate(
            selected, positions, rotations, frames, world, camera, distortion, indices
        )
        errors = (
            np.concatenate([row["errors"] for row in rows]) if rows else np.empty(0)
        )
        metrics[role] = {
            "frames_with_candidates": len(rows),
            "candidate_count": len(errors),
            "capped_mean_frame_rms_px": score(rows) if rows else None,
            "rms_p50_p90_px": np.percentile(errors, [50, 90]).tolist()
            if len(errors)
            else [],
            "candidates_below_15px": int((errors < 15).sum()),
            "rows": [
                {
                    "sample": frames[row["index"]]["sample"],
                    "gate_indices": row["gates"].tolist(),
                    "detection_indices": row["detections"].tolist(),
                    "reprojection_rms_px": row["errors"].tolist(),
                }
                for row in rows
            ],
        }
    return {
        "seed_count": len(seeds),
        "fitted_alternatives": fits,
        "selected_parameters": selected.tolist(),
        "metric_scale": float(np.exp(selected[6])),
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--map-hypotheses", type=Path, required=True)
    parser.add_argument("--track", type=Path, default=TRACK)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    data = json.loads(args.observations.read_text())
    hypotheses = json.loads(args.map_hypotheses.read_text())
    assert (
        hypotheses["observation_sha256"]
        == hashlib.sha256(args.observations.read_bytes()).hexdigest()
    )
    reconstruction = json.loads(args.reconstruction.read_text())
    # Largest component is selected by image registration count, not gate fit.
    component = max(
        reconstruction["components"], key=lambda item: item["registered_images"]
    )
    poses = {item["name"]: item for item in component["poses"]}
    image_rows = {item["name"]: item for item in json.loads(args.images.read_text())}
    frames = [
        frame for frame in data["rows"] if f"{frame['log_time_ns']:020d}.png" in poses
    ]
    positions, rotations = [], []
    for frame in frames:
        pose = poses[f"{frame['log_time_ns']:020d}.png"]
        positions.append(pose["camera_position_reconstruction"])
        rotations.append(np.array(pose["rotation_camera_reconstruction"]).T)
    by_sample = {row["sample"]: row for row in hypotheses["rows"]}
    names, _, _, world = map_geometry(args.track)
    camera = np.array(data["camera_matrix_from_recorded_camera_info"])
    distortion = np.array(data["distortion_from_recorded_camera_info"])
    report = align(
        np.array(positions),
        np.array(rotations),
        frames,
        [by_sample[frame["sample"]] for frame in frames],
        world,
        camera,
        distortion,
    )
    selected = np.array(report["selected_parameters"])
    rotation = Rotation.from_rotvec(selected[:3]).as_matrix()
    trajectory = []
    for name, pose in sorted(poses.items()):
        center = (
            report["metric_scale"]
            * rotation
            @ np.array(pose["camera_position_reconstruction"])
            + selected[3:6]
        )
        trajectory.append(
            {
                "name": name,
                "camera_stamp_s": image_rows[name]["header_stamp_s"],
                "gate_audit_sample": image_rows[name]["gate_audit_sample"],
                "camera_position_world_m": center.tolist(),
                "rotation_world_camera": (
                    rotation @ np.array(pose["rotation_camera_reconstruction"]).T
                ).tolist(),
            }
        )
    report.update(
        {
            "scope": "Offline metric survey-alignment candidate, not trajectory ground truth. Even audit frames select/fit; odd frames check correlated held-out image consistency. All image features, including held-out gate frames, contribute to SfM motion. No dynamics or policy tuning uses these inferred positions yet.",
            "source_hashes": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [
                    args.reconstruction,
                    args.images,
                    args.observations,
                    args.map_hypotheses,
                    args.track,
                    Path(__file__),
                ]
            },
            "selected_component": component["component"],
            "registered_images": component["registered_images"],
            "input_images": reconstruction["input_images"],
            "gate_audit_frames_registered": len(frames),
            "gate_ids": names,
            "declared_choices": {
                "anchor_rotation_consistency_deg": 10,
                "gate_inlier_threshold_px": 15,
                "fit_assignment_threshold_px": 60,
                "robust_loss_scale_px": 5,
                "ranking_cap_px": 50,
                "seed_refinements": 8,
                "assignment_refinements": 4,
            },
            "trajectory": trajectory,
        }
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
