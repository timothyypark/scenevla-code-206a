"""Offline camera relocalization against the surveyed Costa Mesa gate map.

Enumerate gate identities, viewing sides and square symmetries. Match multiple
openings jointly and retain distinct map-pose alternatives. No zero bag position
or simulated ground-truth association is used. Single-opening frames stay ambiguous.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation

from drone_racer.tracks.course import TRACK, PhysicalCourse


def map_geometry(track: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    course = PhysicalCourse(track)
    entries = list(course.contract["gates"].values())
    indices, seen = [], set()
    for index, center in enumerate(course.centers):
        key = tuple(center)
        if not course.virtual[index] and key not in seen:
            indices.append(index)
            seen.add(key)
    return (
        [entries[index]["id"] for index in indices],
        course.centers[indices],
        course.rotations[indices],
        course.keypoints[indices],
    )


def match(
    pose: np.ndarray,
    world: np.ndarray,
    observations: np.ndarray,
    camera: np.ndarray,
    distortion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rotation = cv2.Rodrigues(pose[:3])[0]
    depth = (world @ rotation.T + pose[3:])[:, :, 2]
    pixels = cv2.projectPoints(
        world.reshape(-1, 3), pose[:3], pose[3:], camera, distortion
    )[0].reshape(-1, 4, 2)
    permutations = np.array(
        [
            np.roll(np.arange(4)[::direction], offset)
            for direction in (1, -1)
            for offset in range(4)
        ]
    )
    projected = pixels[:, permutations]
    residual = np.sqrt(
        np.square(observations[:, None, None] - projected[None]).sum(-1).mean(-1)
    )
    permutation = residual.argmin(-1)
    costs = residual.min(-1)
    costs[:, (depth <= 0).any(1)] = 1e9
    rows, columns = linear_sum_assignment(costs)
    order = permutations[permutation[rows, columns]]
    return rows, columns, order, costs[rows, columns]


def solve_frame(
    candidates: list[dict],
    camera: np.ndarray,
    distortion: np.ndarray,
    geometry: tuple[list[str], np.ndarray, np.ndarray, np.ndarray],
) -> dict:
    names, centers, rotations, world = geometry
    candidates = sorted(
        candidates,
        key=lambda item: cv2.contourArea(
            np.array(item["corners_px"], dtype=np.float32)
        ),
        reverse=True,
    )
    # A third or later opening is withheld from fitting and selection entirely.
    fit, withheld = candidates[:2], candidates[2:]
    if len(fit) < 2:
        return {
            "status": "insufficient_openings",
            "fit_openings": len(fit),
            "alternatives": [],
        }
    observations = np.array([item["corners_px"] for item in fit])
    seeds = []
    for item in fit:
        for hypothesis in item["pose_hypotheses"]:
            camera_object = cv2.Rodrigues(np.array(hypothesis["rotation_vector"]))[0]
            translation = np.array(hypothesis["center_camera_m"])
            for center, rotation in zip(centers, rotations):
                for side in (1, -1):
                    basis = np.column_stack(
                        (-side * rotation[:, 1], rotation[:, 2], -side * rotation[:, 0])
                    )
                    for turn in range(4):
                        world_object = (
                            basis
                            @ Rotation.from_euler("z", turn * np.pi / 2).as_matrix()
                        )
                        camera_world = camera_object @ world_object.T
                        offset = translation - camera_world @ center
                        position = -camera_world.T @ offset
                        # Broad surveyed-arena/upright-camera prior, declared explicitly.
                        if not (
                            -25 < position[0] < 25
                            and -15 < position[1] < 55
                            and 0.05 < position[2] < 8
                            and camera_world[1, 2] < -0.25
                        ):
                            continue
                        pose = np.r_[cv2.Rodrigues(camera_world)[0].ravel(), offset]
                        rows, columns, order, errors = match(
                            pose, world, observations, camera, distortion
                        )
                        seeds.append(
                            (
                                float(np.mean(np.minimum(errors, 1000))),
                                pose,
                                rows,
                                columns,
                                order,
                            )
                        )
    seeds.sort(key=lambda item: item[0])
    unique = []
    for seed in seeds:
        rotation = cv2.Rodrigues(seed[1][:3])[0]
        position = -rotation.T @ seed[1][3:]
        if any(
            np.linalg.norm(position - prior_position) < 0.5
            and np.linalg.norm(
                Rotation.from_matrix(rotation @ prior_rotation.T).as_rotvec()
            )
            < 0.1
            for _, prior_position, prior_rotation in unique
        ):
            continue
        unique.append((seed, position, rotation))
        if len(unique) == 24:
            break
    solutions: list[dict] = []
    for (_, pose, rows, columns, order), _, _ in unique:
        objects = np.array(
            [world[column, permutation] for column, permutation in zip(columns, order)]
        ).reshape(-1, 3)
        pixels = observations[rows].reshape(-1, 2)

        def residual(
            parameters: np.ndarray, objects: np.ndarray, pixels: np.ndarray
        ) -> np.ndarray:
            prediction = cv2.projectPoints(
                objects, parameters[:3], parameters[3:], camera, distortion
            )[0].reshape(-1, 2)
            return (prediction - pixels).ravel()

        fitted = least_squares(
            residual,
            pose,
            args=(objects, pixels),
            loss="soft_l1",
            f_scale=3,
            max_nfev=60,
        )
        rotation = cv2.Rodrigues(fitted.x[:3])[0]
        position = -rotation.T @ fitted.x[3:]
        rows, columns, order, errors = match(
            fitted.x, world, observations, camera, distortion
        )
        if not (0.05 < position[2] < 8 and rotation[1, 2] < -0.25):
            continue
        if any(
            np.linalg.norm(position - np.array(solution["camera_position_world_m"]))
            < 0.5
            and np.linalg.norm(
                Rotation.from_matrix(
                    rotation @ np.array(solution["rotation_camera_world"]).T
                ).as_rotvec()
            )
            < 0.1
            for solution in solutions
        ):
            continue
        solutions.append(
            {
                "camera_position_world_m": position.tolist(),
                "rotation_camera_world": rotation.tolist(),
                "translation_camera_world_m": fitted.x[3:].tolist(),
                "fit_gate_ids": [names[index] for index in columns],
                "fit_detection_indices": rows.tolist(),
                "fit_reprojection_rms_px": errors.tolist(),
                "fit_mean_rms_px": float(errors.mean()),
                "fit_inliers_below_15px": int((errors < 15).sum()),
            }
        )
    solutions.sort(
        key=lambda item: (-item["fit_inliers_below_15px"], item["fit_mean_rms_px"])
    )
    # Assess withheld openings only after candidate fitting, ranking and selection.
    if solutions and withheld:
        best = solutions[0]
        pose = np.r_[
            cv2.Rodrigues(np.array(best["rotation_camera_world"]))[0].ravel(),
            best["translation_camera_world_m"],
        ]
        unused = [
            index
            for index, name in enumerate(names)
            if name not in best["fit_gate_ids"]
        ]
        held = np.array([item["corners_px"] for item in withheld])
        rows, columns, _, errors = match(pose, world[unused], held, camera, distortion)
        best["withheld_gate_ids"] = [names[unused[index]] for index in columns]
        best["withheld_detection_indices"] = rows.tolist()
        best["withheld_reprojection_rms_px"] = errors.tolist()
    return {
        "status": "pose_hypotheses" if solutions else "no_pose",
        "fit_openings": len(fit),
        "withheld_openings": len(withheld),
        "alternatives": solutions[:8],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, nargs="+", required=True)
    parser.add_argument("--track", type=Path, default=TRACK)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    geometry = map_geometry(args.track)
    for source in args.observations:
        observations = json.loads(source.read_text())
        assert observations["camera_info_supports_pnp"]
        camera = np.array(observations["camera_matrix_from_recorded_camera_info"])
        distortion = np.array(observations["distortion_from_recorded_camera_info"])
        rows = []
        for frame in observations["rows"]:
            result = solve_frame(
                frame.get("candidates", []), camera, distortion, geometry
            )
            rows.append(
                {
                    "sample": frame["sample"],
                    "log_time_ns": frame.get("log_time_ns"),
                    **result,
                }
            )
            if result["alternatives"]:
                print(
                    json.dumps(
                        {
                            "bag": source.stem,
                            "sample": frame["sample"],
                            "best": result["alternatives"][0],
                        }
                    ),
                    flush=True,
                )
        report = {
            "observation_source": str(source),
            "observation_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "track": str(args.track),
            "track_sha256": hashlib.sha256(args.track.read_bytes()).hexdigest(),
            "scope": "Offline global camera-pose hypotheses from two largest gate openings. Additional detections withheld from fitting/selection; their reprojection is geometric consistency, not independent ground-truth accuracy. No trajectory or IMU fusion yet.",
            "declared_priors": {
                "camera_x_m": [-25, 25],
                "camera_y_m": [-15, 55],
                "camera_height_m": [0.05, 8],
                "camera_down_dot_world_up_max": -0.25,
                "seed_refinements": 24,
                "robust_loss_scale_px": 3,
                "inlier_threshold_px": 15,
            },
            "gate_ids": geometry[0],
            "rows": rows,
        }
        (args.output / f"{source.stem}.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
