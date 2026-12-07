"""Compose semantic missions into conservative, inspectable flight references.

Object front directions are explicit annotations, never inferred from an asset's
arbitrary reconstruction axes. Existing camera-only datasets remain separate.
"""

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from drone_vla.scene import Scene
from drone_vla.trajectory import Trajectory, bearing, connect
from drone_vla.trajectory_validation import Geometry

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Mission:
    data: dict[str, Any]
    scene: Scene
    geometry: Geometry
    hardware: dict[str, Any]

    @classmethod
    def read(cls, suite: Path, name: str) -> "Mission":
        suite = suite.resolve()
        data = yaml.safe_load(suite.read_text())
        assert data["schema"] == "flight_missions_v1"
        selected = next(m for m in data.pop("missions") if m["id"] == name)
        data.update(selected)
        for key in ("scene", "gate_layout", "hardware"):
            data[key] = str((suite.parent / data[key]).resolve())
        scene = Scene.read(Path(data["scene"]), Path(data["gate_layout"]))
        hardware = yaml.safe_load(Path(data["hardware"]).read_text())
        assert data["steps"] and 1 <= data["level"] <= 4
        assert len({s["id"] for s in data["steps"]}) == len(data["steps"])
        for section in ("reference", "limits", "attention", "rates"):
            assert all(math.isfinite(v) and v > 0 for v in data[section].values()), (
                section
            )
        assert all(type(v) is int for v in data["rates"].values())
        assert data["rates"]["physics_hz"] >= 480
        assert 0 <= data["variation"]["start_xy_m"] < 0.2
        assert (
            0
            < data["variation"]["speed_scale"][0]
            <= data["variation"]["speed_scale"][1]
            <= 1
        )
        assert np.isfinite(data["start"]["position_m"]).all()
        assert len(data["start"]["position_m"]) == 3
        assert 30 <= data["camera"]["hfov_deg"] <= 130
        assert -85 <= data["camera"]["pitch_deg"] <= 45
        assert len(data["camera"]["resolution"]) == 2 and all(
            type(v) is int and v > 0 for v in data["camera"]["resolution"]
        )
        allowed = {
            "gate": {"gate", "opening", "direction", "offset_xz_m", "slope_xz"},
            "abort_gate": {"gate", "opening", "direction"},
            "stop": {"position_m", "duration_s"},
            "approach": {
                "target",
                "view",
                "distance_m",
                "duration_s",
                "elevation_deg",
                "distractor",
            },
            "observe": {
                "target",
                "bearing_deg",
                "view",
                "distance_m",
                "duration_s",
                "elevation_deg",
                "distractor",
            },
            "orbit": {
                "target",
                "view",
                "distance_m",
                "duration_s",
                "elevation_deg",
                "arc_deg",
            },
            "find": {"target", "duration_s", "away_s"},
            "leave_return": {"target", "away_position_m"},
        }
        for step in data["steps"]:
            assert step["type"] in allowed, f"Unknown task type: {step['type']}"
            assert set(step) <= {"id", "type"} | allowed[step["type"]], (
                f"Unknown task field: {step}"
            )
            assert step.get("view", "any") in (
                "any",
                "front",
                "behind",
                "side",
                "above",
            )
            if "direction" in step:
                assert step["direction"] in ("forward", "reverse")
            for key in ("distance_m", "duration_s", "away_s"):
                if key in step:
                    assert math.isfinite(step[key]) and step[key] > 0
        assert len({t["name"] for t in data["trials"]}) == len(data["trials"])
        assert any(
            t["name"] == "nominal"
            and t["mass_scale"] == t["authority_scale"] == 1
            and t["initial_offset_m"] == [0, 0, 0]
            for t in data["trials"]
        )
        assert all(
            t["mass_scale"] > 0 and t["authority_scale"] > 0 for t in data["trials"]
        )
        assert 0 < data["limits"]["motor_fraction_max"] < 1
        assert data["rates"]["physics_hz"] % data["rates"]["state_hz"] == 0
        assert data["rates"]["state_hz"] % data["rates"]["capture_hz"] == 0
        return cls(data, scene, Geometry.from_scene(scene), hardware)

    @property
    def radius(self) -> float:
        # Circumsphere encloses the complete propeller envelope at EVERY attitude.
        return float(
            np.linalg.norm(self.hardware["physical"]["collision_envelope_m"]) / 2
        )

    @property
    def planning_radius(self) -> float:
        return (
            self.radius
            + self.data["limits"]["clearance_m"]
            + self.data["limits"]["tracking_m"]
        )

    def target(self, name: str) -> dict[str, Any]:
        annotation = self.data["objects"][name]
        boxes = [
            b for b in self.geometry.data["boxes"] if f"/Objects/{name}/" in b["name"]
        ]
        assert boxes, f"No object geometry for {name}"
        low = np.min(
            [np.array(b["center"]) - np.abs(b["rotation"]) @ b["half"] for b in boxes],
            axis=0,
        )
        high = np.max(
            [np.array(b["center"]) + np.abs(b["rotation"]) @ b["half"] for b in boxes],
            axis=0,
        )
        center = (low + high) / 2
        return {
            "name": name,
            "center": center.tolist(),
            "half": ((high - low) / 2).tolist(),
            **annotation,
        }

    def aperture(self, step: dict[str, Any]) -> dict[str, Any]:
        return next(
            a
            for a in self.geometry.data["apertures"]
            if a["gate"] == step["gate"] and a["opening"] == step["opening"]
        )


def compile_mission(mission: Mission, seed: int) -> tuple[Trajectory, dict[str, Any]]:
    """Compile phases; no claimed dynamics/visibility qualification at this stage."""
    d, geo = mission.data, mission.geometry
    rng = np.random.default_rng(seed)
    radius = mission.planning_radius
    start = np.array(d["start"]["position_m"], dtype=float)
    start[:2] += rng.uniform(
        -d["variation"]["start_xy_m"], d["variation"]["start_xy_m"], 2
    )
    assert geo.clear(start, start, radius), "start clearance"
    points = [start]
    angles = [np.array([math.radians(d["start"]["yaw_deg"]), 0.0])]
    durations: list[float] = []
    indices: list[int] = []
    phases: list[dict[str, Any]] = []
    expected: list[dict[str, Any]] = []
    speed_scale = rng.uniform(*d["variation"]["speed_scale"])
    pitch = math.radians(d["camera"]["pitch_deg"])
    continuous = d.get("continuous_transit", False)

    def phase(
        step: dict[str, Any],
        kind: str,
        target: dict[str, Any],
        attention: str = "transition",
    ) -> int:
        phases.append(
            {
                "id": f"{step['id']}:{len(phases)}",
                "task_step": step["id"],
                "kind": kind,
                "target": target,
                "attention": attention,
                "start_s": sum(durations),
                "end_s": sum(durations),
                "requirements": copy.deepcopy(step),
            }
        )
        return len(phases) - 1

    def add(
        point: np.ndarray, idx: int, hold: float = 0, yaw: float | None = None
    ) -> None:
        prev = points[-1]
        target = phases[idx]["target"]
        angle = angles[-1].copy()
        if target:
            angle[0] = bearing(np.array(target["center"]) - point, angle)[0]
        elif np.linalg.norm(point - prev) > 1e-6:
            angle[0] = bearing(point - prev, angle)[0]
        if yaw is not None:
            angle[0] = yaw
        angle[0] = (
            angles[-1][0]
            + (angle[0] - angles[-1][0] + math.pi) % (2 * math.pi)
            - math.pi
        )
        angle[1] = pitch
        distance = np.linalg.norm(point - prev)
        turn = abs(angle[0] - angles[-1][0])
        limits = d["reference"]
        duration = (
            max(
                0.1,
                hold,
                1.875 * distance / limits["speed_m_s"],
                math.sqrt(6 * distance / limits["acceleration_m_s2"]),
                (60 * distance / limits["jerk_m_s3"]) ** (1 / 3),
                1.875 * turn / math.radians(limits["yaw_rate_deg_s"]),
                math.sqrt(6 * turn / math.radians(limits["yaw_acceleration_deg_s2"])),
            )
            / speed_scale
        )
        durations.append(float(duration))
        indices.append(idx)
        points.append(np.array(point, dtype=float))
        angles.append(angle)
        phases[idx]["end_s"] = sum(durations)

    def travel(point: np.ndarray, idx: int, direct: bool = False) -> None:
        assert geo.clear(point, point, radius), (
            f"destination clearance: {point.tolist()}"
        )
        route = [point] if direct else connect(points[-1], point, geo, radius)
        for node in route:
            assert geo.clear(points[-1], node, radius, True), (
                "connector intersects obstacle or unintended gate"
            )
            if np.linalg.norm(node - points[-1]) > 1e-5:
                add(node, idx)

    for step in d["steps"]:
        kind = step["type"]
        if kind in ("gate", "abort_gate"):
            aperture = mission.aperture(step)
            center = np.array(aperture["center"])
            rotation = np.array(aperture["rotation"])
            normal = rotation[:, 1] * (1 if step["direction"] == "forward" else -1)
            distance = d["reference"]["gate_standoff_m"]
            assert distance > aperture["half"][1] + radius
            target = {
                "name": f"gate_{step['gate']}_{step['opening']}",
                "center": center.tolist(),
                "half": (
                    np.abs(rotation)
                    @ np.array([aperture["half"][0], 0, aperture["half"][2]])
                ).tolist(),
            }
            if kind == "abort_gate":
                # Deliberately bad projected crossing, but never enter the gate slab.
                offset = rotation[:, 0] * (aperture["half"][0] + radius * 0.5)
                near = center - normal * distance + offset
                far = near - normal * d["reference"]["retreat_m"]
                idx = phase(step, "route_to_abort", target)
                travel(far, idx)
                idx = phase(step, "misaligned_approach", target)
                travel(near, idx, True)
                phases[idx]["gate_plane"] = {
                    "center": center.tolist(),
                    "normal": normal.tolist(),
                    "minimum_standoff_m": aperture["half"][1] + radius,
                }
                idx = phase(step, "abort_back_away", target)
                travel(far, idx, True)
            # Offset and slope use the gate's lateral/vertical axes. The attention
            # target remains the surveyed opening center for an oblique passage.
            axes = rotation[:, [0, 2]]
            midpoint = center + axes @ np.asarray(step.get("offset_xz_m", [0, 0]))
            passage = normal + axes @ np.asarray(step.get("slope_xz", [0, 0]))
            idx = phase(step, "gate_align", target)
            approach_distance = distance + (0.18 if continuous else 0)
            travel(midpoint - passage * approach_distance, idx)
            heading = math.atan2(normal[1], normal[0])
            if not continuous:
                add(points[-1], idx, 2, heading)
            idx = phase(step, "gate_observe", target, "visible")
            if continuous:
                # Acquire the opening along its approach line while moving.
                distance -= 0.10
                assert distance > aperture["half"][1] + radius
                add(midpoint - passage * distance, idx, 1.5, heading)
            else:
                add(points[-1], idx, 2, heading)
            idx = phase(step, "gate_cross", {}, "passage")
            end = midpoint + passage * distance
            assert geo.clear(points[-1], end, radius), "gate corridor clearance"
            add(end, idx, yaw=math.atan2(normal[1], normal[0]))
            expected.append(
                {
                    "id": phases[idx]["id"],
                    "gate": step["gate"],
                    "opening": step["opening"],
                    "direction": step["direction"],
                }
            )
            continue
        if kind == "stop":
            idx = phase(step, "stop", {})
            travel(np.array(step["position_m"], dtype=float), idx)
            add(points[-1], idx, step.get("duration_s", 2))
            continue
        assert kind in ("approach", "observe", "orbit", "find", "leave_return"), (
            f"Unknown task {kind}"
        )
        target = mission.target(step["target"])
        center = np.array(target["center"])
        if kind == "find":
            idx = phase(step, "search_away", target, "absent")
            away = bearing(center - points[-1], angles[-1])[0] + math.pi
            # This is the initial condition, not a teleport during execution.
            assert len(points) == 1, "find must be the initial step"
            angles[0][0] = away
            add(points[-1], idx, step.get("away_s", 1), away)
            idx = phase(step, "acquire", target)
            add(points[-1], idx, 1)
            idx = phase(step, "observe", target, "visible")
            add(points[-1], idx, step.get("duration_s", 2))
            continue
        if kind == "leave_return":
            idx = phase(step, "observe", target, "visible")
            add(points[-1], idx, 2)
            origin = points[-1].copy()
            away_yaw = bearing(origin - center, angles[-1])[0]
            idx = phase(step, "depart", {})
            travel(np.array(step["away_position_m"], dtype=float), idx)
            add(points[-1], idx, 1, away_yaw)
            idx = phase(step, "out_of_view", target, "absent")
            add(points[-1], idx, 2, away_yaw)
            idx = phase(step, "return", target)
            travel(origin, idx)
            idx = phase(step, "reobserve", target, "visible")
            add(origin, idx, 2)
            continue
        view = step.get("view", "any")
        directional = view in ("front", "behind", "side")
        front = math.radians(target["front_yaw_world_deg"])
        angle = {
            "front": front,
            "behind": front + math.pi,
            "side": front + math.pi / 2,
        }.get(view, math.atan2(points[-1][1] - center[1], points[-1][0] - center[0]))
        if "bearing_deg" in step:
            assert view == "any" and math.isfinite(step["bearing_deg"])
            angle = math.radians(step["bearing_deg"])
        angle += math.radians(
            rng.uniform(
                -d["variation"]["view_jitter_deg"], d["variation"]["view_jitter_deg"]
            )
        )
        distance = step.get("distance_m", 1.05)
        elevation = math.radians(
            step.get("elevation_deg", 35 if view == "above" else 0)
        )
        point = center + distance * np.array(
            [math.cos(angle), math.sin(angle), math.tan(elevation)]
        )
        point[2] = max(point[2], 0.65)
        if directional and kind == "approach":
            staging = point + 0.25 * np.array([math.cos(angle), math.sin(angle), 0])
            idx = phase(step, "route_to_viewpoint", target)
            travel(staging, idx)
            add(staging, idx, 2)
            idx = phase(step, "directional_approach", target, "visible")
            phases[idx].update(directional=True, expected_view_yaw=angle)
            travel(point, idx, True)
        else:
            idx = phase(step, "approach", target)
            travel(point, idx)
        add(point, idx, 1)
        idx = phase(step, "observe", target, "visible")
        phases[idx].update(
            view=view,
            directional=directional,
            expected_view_yaw=angle,
            expected_elevation=elevation,
            anchor=point.tolist(),
        )
        add(point, idx, step.get("duration_s", 2))
        if kind == "orbit":
            arc = math.radians(step.get("arc_deg", 360))
            assert 30 <= abs(math.degrees(arc)) <= 360
            idx = phase(step, "orbit", target, "visible")
            phases[idx].update(
                orbit_radius_m=distance, orbit_arc_rad=arc, orbit_center=center.tolist()
            )
            for theta in np.linspace(
                angle, angle + arc, max(3, math.ceil(abs(arc) / math.radians(10))) + 1
            )[1:]:
                node = center + distance * np.array(
                    [math.cos(theta), math.sin(theta), math.tan(elevation)]
                )
                node[2] = point[2]
                travel(node, idx, True)
    idx = phase({"id": "terminal_hover"}, "terminal_hover", {})
    add(points[-1], idx, 3, angles[-1][0])
    hz = d["rates"]["capture_hz"]
    durations[-1] += math.ceil(sum(durations) * hz) / hz - sum(durations)
    phases[-1]["end_s"] = sum(durations)
    trajectory = Trajectory(
        np.array(points),
        np.array(angles),
        np.array(durations),
        np.array(indices, dtype=np.int32),
        continuous_transit=continuous,
    )
    geo.score(trajectory.points, np.r_[0, np.cumsum(durations)], expected, radius)
    return trajectory, {
        "seed": seed,
        "phases": phases,
        "expected_passages": expected,
        "planning_radius_m": radius,
        "body_radius_m": mission.radius,
        "duration_s": trajectory.duration,
        "speed_scale": float(speed_scale),
        "mission": d,
    }
