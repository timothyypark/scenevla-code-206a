"""Render survey-alignment alternatives and fixed withheld-image overlays."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from drone_racer.tracks.course import TRACK
from drone_racer.vio.localize_gate_map import map_geometry

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--track", type=Path, default=TRACK)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data = json.loads(args.alignment.read_text())
    observations = json.loads(args.observations.read_text())
    names, _, _, world = map_geometry(args.track)
    trajectory = data["trajectory"]
    times = np.array([row["camera_stamp_s"] for row in trajectory])
    times -= times[0]
    positions = np.array([row["camera_position_world_m"] for row in trajectory])
    speed = np.linalg.norm(np.diff(positions, axis=0), axis=1) / np.diff(times)
    contiguous = np.diff(times) <= 1
    displayed = positions.copy()
    displayed[1:][~contiguous] = np.nan
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    xy, height, velocity, residual = axes.ravel()
    centers = world.mean(1)
    for name, center, corners in zip(names, centers, world):
        xy.plot(corners[:2, 0], corners[:2, 1], color="black", linewidth=2)
        xy.annotate(
            name, center[:2], xytext=(3, 3), textcoords="offset points", fontsize=8
        )
    xy.plot(displayed[:, 0], displayed[:, 1], color="steelblue", alpha=0.4)
    colored = xy.scatter(positions[:, 0], positions[:, 1], c=times, s=5, cmap="viridis")
    figure.colorbar(colored, ax=xy, label="Camera time (s)")
    chosen = np.array(data["selected_parameters"])
    original = (
        (positions - chosen[3:6])
        @ Rotation.from_rotvec(chosen[:3]).as_matrix()
        / np.exp(chosen[6])
    )
    distinct = [positions]
    for alternative in data["fitted_alternatives"][1:]:
        values = np.array(
            alternative["parameters_rotation_vector_translation_log_scale"]
        )
        candidate = (
            np.exp(values[6])
            * original
            @ Rotation.from_rotvec(values[:3]).as_matrix().T
            + values[3:6]
        )
        if any(
            np.linalg.norm(candidate - previous, axis=1).mean() < 1
            for previous in distinct
        ):
            continue
        distinct.append(candidate)
        xy.plot(
            candidate[:, 0],
            candidate[:, 1],
            alpha=0.6,
            linestyle="--",
            label=f"Alternative: fit {alternative['fitting_capped_rms_px']:.2f} px",
        )
        if len(distinct) == 3:
            break
    xy.set(
        title="Costa Mesa: location alternatives remain",
        xlabel="Survey x (m)",
        ylabel="Survey y (m)",
        aspect="equal",
    )
    if len(distinct) > 1:
        xy.legend(fontsize=8, loc="lower left")
    height.plot(times, displayed[:, 2])
    height.scatter(times, positions[:, 2], s=3)
    height.axhline(0, color="black", linewidth=0.5)
    height.set(
        title="Candidate camera height", xlabel="Camera time (s)", ylabel="Survey z (m)"
    )
    velocity.scatter(((times[:-1] + times[1:]) / 2)[contiguous], speed[contiguous], s=5)
    velocity.set(
        title="Adjacent-frame displacement / elapsed time",
        xlabel="Camera time (s)",
        ylabel="Camera speed (m/s)",
    )
    for role, marker in [("fit_even", "o"), ("withheld_odd", "x")]:
        rows = data["metrics"][role]["rows"]
        samples = [row["sample"] for row in rows for _ in row["reprojection_rms_px"]]
        errors = [error for row in rows for error in row["reprojection_rms_px"]]
        residual.scatter(samples, errors, s=15, marker=marker, label=role)
    residual.axhline(15, color="black", linestyle="--", linewidth=1)
    residual.set(
        yscale="log",
        xlabel="Original gate-audit sample",
        ylabel="Opening corner RMS (full-resolution px)",
        title="Map reprojection: all assigned observations",
    )
    residual.legend()
    figure.suptitle(
        f"{args.observations.stem}: offline candidate, no independent position truth\n{data['registered_images']}/{data['input_images']} images in largest component; scale {data['metric_scale']:.4f} m / SfM unit"
    )
    for axis in axes.ravel():
        axis.grid(alpha=0.2)
    figure.savefig(args.output / "trajectory.png", dpi=150)
    figure.savefig(args.output / "trajectory.svg")
    plt.close(figure)

    # Predetermined odd sample indices, with missing/unregistered cases visible.
    samples = [1, 21, 41, 61, 81, 101]
    panel = Image.new("RGB", (1440, 660), "white")
    draw = ImageDraw.Draw(panel)
    draw.text(
        (12, 8),
        "Fixed withheld samples: green detections, magenta survey projections. Labels are inferred, not verified.",
        fill="black",
    )
    by_sample = {
        row["gate_audit_sample"]: row
        for row in trajectory
        if row["gate_audit_sample"] is not None
    }
    checks = {row["sample"]: row for row in data["metrics"]["withheld_odd"]["rows"]}
    camera = np.array(observations["camera_matrix_from_recorded_camera_info"])
    distortion = np.array(observations["distortion_from_recorded_camera_info"])
    source_rows = {row["sample"]: row for row in observations["rows"]}
    for tile, sample in enumerate(samples):
        x, y = (tile % 3) * 480, 30 + (tile // 3) * 310
        row = by_sample.get(sample)
        if row is None:
            draw.text((x + 8, y + 10), f"Sample {sample}: not registered", fill="black")
            continue
        frame = cv2.imread(str(args.images / row["name"]))
        assert frame is not None
        rotation = np.array(row["rotation_world_camera"]).T
        translation = -rotation @ np.array(row["camera_position_world_m"])
        for candidate in source_rows[sample]["candidates"]:
            corners = np.array(candidate["corners_px"]) / 2
            cv2.polylines(
                frame, [corners.round().astype(np.int32)], True, (0, 255, 0), 2
            )
        check = checks.get(sample)
        if check:
            for gate in check["gate_indices"]:
                pixels = (
                    cv2.projectPoints(
                        world[gate],
                        cv2.Rodrigues(rotation)[0],
                        translation,
                        camera,
                        distortion,
                    )[0].reshape(4, 2)
                    / 2
                )
                cv2.polylines(
                    frame, [pixels.round().astype(np.int32)], True, (255, 0, 255), 2
                )
            caption = ", ".join(
                f"{names[g]} {e:.1f}px"
                for g, e in zip(check["gate_indices"], check["reprojection_rms_px"])
            )
        else:
            caption = "No detected opening"
        panel.paste(
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((480, 270)),
            (x, y),
        )
        draw.text((x + 8, y + 275), f"Sample {sample}: {caption}", fill="black")
    panel.save(args.output / "withheld_overlays.jpg", quality=95)
    metrics = {
        "duration_s": float(times[-1]),
        "camera_position_min_m": positions.min(0).tolist(),
        "camera_position_max_m": positions.max(0).tolist(),
        "adjacent_camera_speed_p50_p90_p99_max_m_s": np.r_[
            np.percentile(speed, [50, 90, 99]), speed.max()
        ].tolist(),
        "registered_time_gap_p50_p90_max_s": np.r_[
            np.percentile(np.diff(times), [50, 90]), np.diff(times).max()
        ].tolist(),
        "registered_gaps_over_one_second": int((~contiguous).sum()),
        "overlay_samples": samples,
        "limits": "Differenced camera speed is unsmoothed and includes reconstruction error. Plotted selected-trajectory lines break at gaps over one second, and the speed plot omits those intervals. Reported speed percentiles retain all intervals. Alternative map placements are not resolved by selecting the smallest residual.",
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
