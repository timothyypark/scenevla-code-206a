"""Independent acceptance of executed motor-driven traces and task attention."""

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from drone_vla.missions import Mission
from drone_vla.trajectory import OPTICAL_TO_RIG


def visible(
    pose: np.ndarray, target: dict[str, Any], mission: Mission
) -> tuple[bool, float]:
    """Projected proxy landmarks and opaque proxy occlusion, not splat pixels."""
    camera = mission.data["camera"]
    width, height = camera["resolution"]
    tangent = math.tan(math.radians(camera["hfov_deg"]) / 2)
    center = np.array(target["center"])
    half = np.array(target["half"])
    offsets = np.r_[np.zeros((1, 3)), np.eye(3) * half, -np.eye(3) * half]
    points = center + offsets
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    margin = mission.data["attention"]["center_margin_fraction"]
    z = np.maximum(local[:, 2], 1e-9)
    projected = (
        (local[:, 2] > 0.03)
        & (np.abs(local[:, 0] / z) < tangent)
        & (np.abs(local[:, 1] / z) < tangent * height / width)
    )
    centered = bool(
        local[0, 2] > 0.03
        and abs(local[0, 0] / z[0]) < tangent * (1 - 2 * margin)
        and abs(local[0, 1] / z[0]) < tangent * height / width * (1 - 2 * margin)
    )
    geo = mission.geometry
    # Ignore the target's own proxy. Other objects and gate solids occlude it.
    others = np.array(
        [f"/Objects/{target['name']}/" not in b["name"] for b in geo.data["boxes"]]
    )
    origin = np.einsum("ni,nij->nj", pose[:3, 3] - geo.centers, geo.rotations)
    for i, point in enumerate(points):
        delta = np.einsum("i,nij->nj", point - pose[:3, 3], geo.rotations)
        parallel = np.abs(delta) < 1e-12
        denominator = np.where(parallel, 1, delta)
        first, last = (
            (-geo.half - origin) / denominator,
            (geo.half - origin) / denominator,
        )
        entry = np.where(parallel, -np.inf, np.minimum(first, last)).max(axis=1)
        leave = np.where(parallel, np.inf, np.maximum(first, last)).min(axis=1)
        excluded = np.any(parallel & (np.abs(origin) > geo.half), axis=1)
        occluded = (
            others & ~excluded & (np.maximum(entry, 0) < np.minimum(leave, 0.995))
        )
        projected[i] &= not occluded.any()
    return centered and bool(projected[0]), float(projected.mean())


def validate_trace(
    mission: Mission, meta: dict[str, Any], trace: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Use physics-rate states; failures remain data, never silently accepted."""
    failures: list[str] = []
    limits = mission.data["limits"]
    t, p = trace["t_sim"], trace["position"]
    finite = all(np.isfinite(v).all() for v in trace.values())
    if not finite:
        return {
            "passed": False,
            "failures": ["nonfinite state"],
            "metrics": {},
            "phases": [],
        }
    hz = mission.data["rates"]["physics_hz"]
    if (
        not np.allclose(t, np.arange(len(t)) / hz, atol=1e-10, rtol=0)
        or abs(t[-1] - meta["duration_s"]) > 1 / hz
    ):
        failures.append("invalid simulation clock or incomplete duration")
    if not np.allclose(np.linalg.norm(trace["orientation_wxyz"], axis=1), 1, atol=1e-6):
        failures.append("nonunit body quaternion")
    rotations = Rotation.from_quat(
        np.roll(trace["orientation_wxyz"], -1, axis=1)
    ).as_matrix()
    mount = (
        Rotation.from_euler(
            "y", -mission.data["camera"]["pitch_deg"], degrees=True
        ).as_matrix()
        @ OPTICAL_TO_RIG
    )
    if not np.allclose(
        trace["T_world_camera_optical"][:, :3, :3], rotations @ mount, atol=1e-6, rtol=0
    ) or not np.allclose(
        trace["T_world_camera_optical"][:, :3, 3], p, atol=1e-6, rtol=0
    ):
        failures.append("camera is not rigidly attached to executed body")
    dt = np.diff(t)
    acceleration = np.diff(trace["velocity_world"], axis=0) / dt[:, None]
    angular_acceleration = np.diff(trace["angular_velocity_rig"], axis=0) / dt[:, None]
    maxima = {
        "speed_m_s": np.linalg.norm(trace["velocity_world"], axis=1).max(),
        "acceleration_m_s2": np.linalg.norm(acceleration, axis=1).max(),
        "jerk_m_s3": np.linalg.norm(
            np.diff(acceleration, axis=0) / dt[1:, None], axis=1
        ).max(),
        "body_rate_deg_s": np.rad2deg(
            np.linalg.norm(trace["angular_velocity_rig"], axis=1)
        ).max(),
        "angular_acceleration_deg_s2": np.rad2deg(
            np.linalg.norm(angular_acceleration, axis=1)
        ).max(),
        "tilt_deg": np.rad2deg(np.arccos(np.clip(rotations[:, 2, 2], -1, 1))).max(),
        "tracking_m": np.linalg.norm(p - trace["reference_position"], axis=1).max(),
        "motor_fraction_max": trace["requested_motor_fraction"].max(),
    }
    for key, value in maxima.items():
        if value > limits[key] + 1e-7:
            failures.append(f"{key}: {value:.6g} > {limits[key]}")
    minimum_motor = float(trace["requested_motor_fraction"].min())
    if minimum_motor < limits["motor_fraction_min"]:
        failures.append(f"motor_fraction_min: {minimum_motor:.6g}")
    if np.any(trace["allocation_clipped"]):
        failures.append("actuator allocation clipped")
    events: list[dict[str, Any]] = []
    try:
        events = mission.geometry.score(
            p, t, meta["expected_passages"], mission.radius + limits["clearance_m"]
        )
    except AssertionError as exc:
        failures.append(str(exc))
    end = t >= t[-1] - 1
    for key, values, bound in (
        (
            "terminal_speed",
            np.linalg.norm(trace["velocity_world"][end], axis=1),
            limits["terminal_speed_m_s"],
        ),
        (
            "terminal_rates",
            np.rad2deg(np.linalg.norm(trace["angular_velocity_rig"][end], axis=1)),
            limits["terminal_body_rate_deg_s"],
        ),
        (
            "terminal_position",
            np.linalg.norm(p[end] - trace["reference_position"][-1], axis=1),
            limits["terminal_position_m"],
        ),
    ):
        if values.max() > bound:
            failures.append(f"{key}: {values.max():.6g} > {bound}")
    phase_reports = []
    attention = mission.data["attention"]
    frame_stride = (
        mission.data["rates"]["physics_hz"] // mission.data["rates"]["capture_hz"]
    )
    frames = np.arange(0, len(t), frame_stride)
    for index, phase in enumerate(meta["phases"]):
        selected = np.flatnonzero(trace["step_index"] == index)
        report: dict[str, Any] = {
            "id": phase["id"],
            "kind": phase["kind"],
            "failures": [],
        }
        errors = report["failures"]
        if not len(selected):
            errors.append("phase not executed")
            failures.append(f"{phase['id']}: phase not executed")
            phase_reports.append(report)
            continue
        positions = p[selected]
        if phase["kind"] == "gate_cross":
            speed = np.linalg.norm(trace["velocity_world"][selected], axis=1).max()
            if speed > limits["gate_speed_m_s"]:
                errors.append("gate speed limit")
        if phase["kind"] == "misaligned_approach":
            plane = phase["gate_plane"]
            standoff = -(positions - np.array(plane["center"])) @ np.array(
                plane["normal"]
            )
            if standoff.min() < plane["minimum_standoff_m"]:
                errors.append("abort entered protected gate slab")
        if phase["kind"] == "abort_back_away" and (
            np.linalg.norm(positions[-1] - positions[0])
            < mission.data["reference"]["retreat_m"] - 2 * limits["tracking_m"]
        ):
            errors.append("insufficient retreat")
        if phase.get("directional"):
            if not phase["target"]["front_confirmed"]:
                errors.append("object front direction unconfirmed")
            delta = positions - np.array(phase["target"]["center"])
            angle = np.arctan2(delta[:, 1], delta[:, 0]) - phase["expected_view_yaw"]
            error = np.abs(np.arctan2(np.sin(angle), np.cos(angle)))
            if error.max() > math.radians(attention["view_tolerance_deg"]):
                errors.append("wrong object-relative viewpoint")
        if phase.get("view") == "above":
            delta = positions - np.array(phase["target"]["center"])
            elevation = np.arctan2(delta[:, 2], np.linalg.norm(delta[:, :2], axis=1))
            if np.min(elevation) < phase["expected_elevation"] - math.radians(
                attention["view_tolerance_deg"]
            ):
                errors.append("not above target")
        if phase["kind"] == "orbit":
            delta = positions - np.array(phase["orbit_center"])
            angle = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
            arc = angle[-1] - angle[0]
            report["executed_arc_deg"] = float(np.rad2deg(arc))
            if abs(arc - phase["orbit_arc_rad"]) > math.radians(5):
                errors.append("incomplete orbit arc")
            if (
                np.max(
                    np.abs(
                        np.linalg.norm(delta[:, :2], axis=1) - phase["orbit_radius_m"]
                    )
                )
                > 0.06
            ):
                errors.append("orbit radius error")
        f = frames[trace["step_index"][frames] == index]
        if phase["attention"] in ("visible", "absent"):
            observed = [
                visible(trace["T_world_camera_optical"][i], phase["target"], mission)
                for i in f
            ]
            good = np.array(
                [
                    centered and extent >= attention["minimum_landmark_fraction"]
                    for centered, extent in observed
                ]
            )
            # Absence means no proxy landmarks visible, NOT merely off-center.
            absent = np.array([extent == 0 for _, extent in observed])
            hits = good if phase["attention"] == "visible" else absent
            fraction = float(hits.mean()) if len(hits) else 0
            report["attention_fraction"] = fraction
            longest = current = 0
            for hit in hits:
                current = current + 1 if hit else 0
                longest = max(longest, current)
            report["continuous_dwell_s"] = longest / mission.data["rates"]["capture_hz"]
            if (
                fraction < attention["minimum_visible_fraction"]
                or report["continuous_dwell_s"] < attention["minimum_dwell_s"]
            ):
                errors.append(f"attention {phase['attention']} failed")
        distractor = phase["requirements"].get("distractor")
        if distractor and phase["attention"] == "visible":
            distractor_target = mission.target(distractor)
            fraction = (
                np.mean(
                    [
                        visible(
                            trace["T_world_camera_optical"][i],
                            distractor_target,
                            mission,
                        )[1]
                        > 0
                        for i in f
                    ]
                )
                if len(f)
                else 0
            )
            report["distractor_visible_fraction"] = float(fraction)
            if fraction < attention["minimum_visible_fraction"]:
                errors.append("distractor is not visible")
        failures.extend(f"{phase['id']}: {e}" for e in errors)
        phase_reports.append(report)
    return {
        "passed": not failures,
        "failures": failures,
        "metrics": {k: float(v) for k, v in maxima.items()},
        "minimum_motor_fraction": minimum_motor,
        "minimum_clearance_lower_bound_m": clearance_lower_bound(mission, p),
        "events": events,
        "phases": phase_reports,
        "visibility_scope": "7 projected proxy landmarks and proxy occlusion; rendered splat visibility NOT verified",
        "safety_scope": "configured simulated envelope and modeled geometry only; not physical flight certification",
    }


def clearance_lower_bound(mission: Mission, positions: np.ndarray) -> float:
    """Sphere-to-proxy/net distance; subtract intersample travel for a swept bound."""
    geo = mission.geometry
    minimum = float(np.minimum(positions - geo.lower, geo.upper - positions).min())
    for start in range(0, len(positions), 2048):
        local = np.einsum(
            "bni,nij->bnj",
            positions[start : start + 2048, None, :] - geo.centers,
            geo.rotations,
        )
        delta = np.abs(local) - geo.half
        distances = np.linalg.norm(np.maximum(delta, 0), axis=2) + np.minimum(
            np.max(delta, axis=2), 0
        )
        minimum = min(minimum, float(distances.min()))
    travel = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).max())
    return minimum - mission.radius - travel
