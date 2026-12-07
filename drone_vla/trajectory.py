"""Seeded CPU route compilation and analytic C2 camera motion."""

import heapq
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.interpolate import BPoly, PchipInterpolator
from scipy.spatial.transform import Rotation

from drone_vla.scene import Scene
from drone_vla.trajectory_validation import Geometry

OPTICAL_TO_RIG = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


@dataclass
class Task:
    path: Path
    data: dict[str, Any]
    scene: Scene
    geometry: Geometry

    @classmethod
    def read(cls, path: Path) -> "Task":
        path = path.resolve()
        d = yaml.safe_load(path.read_text())
        assert set(d) == {
            "schema",
            "task_id",
            "scene",
            "gate_layout",
            "start",
            "steps",
            "motion",
            "camera",
            "variation",
        }
        assert d["schema"] == "synthetic_task_v1" and isinstance(d["task_id"], str)
        scene = Scene.read(path.parent / d["scene"], path.parent / d["gate_layout"])
        geo = Geometry.from_scene(scene)
        assert set(d["start"]) == {"position_m", "yaw_deg"}
        assert np.asarray(d["start"]["position_m"]).shape == (3,)
        assert np.isfinite([*d["start"]["position_m"], d["start"]["yaw_deg"]]).all()
        motion = d["motion"]
        assert set(motion) == {
            "clearance_radius_m",
            "obstacle_margin_m",
            "max_speed_m_s",
            "max_acceleration_m_s2",
            "max_jerk_m_s3",
            "max_angular_speed_deg_s",
            "max_angular_acceleration_deg_s2",
            "approach_distance_m",
            "exit_distance_m",
        }
        assert all(
            type(v) in (int, float) and math.isfinite(v) and v > 0
            for v in motion.values()
        )
        camera = d["camera"]
        assert set(camera) == {
            "resolution",
            "hfov_deg",
            "capture_hz",
            "state_hz",
            "orientation_mode",
        }
        assert (
            all(type(n) is int and n > 0 for n in camera["resolution"])
            and len(camera["resolution"]) == 2
        )
        assert 30 <= camera["hfov_deg"] <= 130
        assert all(
            type(camera[k]) is int and camera[k] > 0 for k in ("state_hz", "capture_hz")
        )
        assert camera["state_hz"] % camera["capture_hz"] == 0
        assert camera["orientation_mode"] in ("path_heading", "look_through_next_gate")
        var = d["variation"]
        assert set(var) == {
            "base_seed",
            "episodes",
            "start_xy_radius_m",
            "crossing_offset_max_m",
            "connector_offset_max_m",
            "speed_scale_range",
            "gaze_offset_max_deg",
            "max_attempts_per_episode",
        }
        assert all(
            type(var[k]) is int and var[k] >= 0
            for k in ("base_seed", "episodes", "max_attempts_per_episode")
        )
        assert var["episodes"] > 0 and var["max_attempts_per_episode"] > 0
        for k in (
            "start_xy_radius_m",
            "crossing_offset_max_m",
            "connector_offset_max_m",
            "gaze_offset_max_deg",
        ):
            assert math.isfinite(var[k]) and var[k] >= 0
        assert (
            len(var["speed_scale_range"]) == 2
            and 0 < var["speed_scale_range"][0] <= var["speed_scale_range"][1] <= 1
        )
        assert d["steps"] and len({s["id"] for s in d["steps"]}) == len(d["steps"])
        for s in d["steps"]:
            assert isinstance(s["id"], str) and s["id"]
            if s["type"] == "gate":
                assert set(s) == {"id", "type", "gate", "opening", "direction"}
                assert type(s["gate"]) is int and s["direction"] in (
                    "forward",
                    "reverse",
                )
                assert any(
                    a["gate"] == s["gate"] and a["opening"] == s["opening"]
                    for a in geo.data["apertures"]
                ), f"Unknown/disabled opening: {s}"
            elif s["type"] == "waypoint":
                assert set(s) == {"id", "type", "position_m"}
                assert (
                    np.asarray(s["position_m"]).shape == (3,)
                    and np.isfinite(s["position_m"]).all()
                )
            else:
                assert s["type"] == "hold" and set(s) <= {
                    "id",
                    "type",
                    "duration_s",
                    "look_at",
                }
                assert 0 < s["duration_s"] < 3600 and math.isfinite(s["duration_s"])
                if "look_at" in s:
                    target_point(s["look_at"], scene)
        return cls(path, d, scene, geo)

    @property
    def radius(self) -> float:
        return (
            self.data["motion"]["clearance_radius_m"]
            + self.data["motion"]["obstacle_margin_m"]
        )


def target_point(target: Any, scene: Scene) -> np.ndarray:
    if isinstance(target, str):
        objects = {o["name"]: o for o in scene.settings["objects"]}
        assert target in objects, f"Unknown look-at object {target}"
        obj = objects[target]
        return np.asarray(obj["position_m"]) + [0, 0, obj["max_span_m"] / 2]
    point = np.asarray(target, dtype=float)
    assert point.shape == (3,) and np.isfinite(point).all()
    return point


def connect(
    a: np.ndarray, b: np.ndarray, geo: Geometry, radius: float
) -> list[np.ndarray]:
    """Direct connection, then finite six-neighbor A* with swept edge checks."""
    if geo.clear(a, b, radius, True):
        return [b]
    for cell in (0.10, 0.05):
        origin = geo.lower + radius + cell
        shape = np.floor((geo.upper - radius - origin) / cell).astype(int) + 1
        start = tuple(np.rint((a - origin) / cell).astype(int).tolist())
        goal = tuple(np.rint((b - origin) / cell).astype(int).tolist())

        def point(
            node: tuple[int, ...], origin: np.ndarray = origin, cell: float = cell
        ) -> np.ndarray:
            return origin + np.asarray(node) * cell

        if not geo.clear(a, point(start), radius, True) or not geo.clear(
            point(goal), b, radius, True
        ):
            continue
        queue = [(float(np.linalg.norm(point(start) - b)), 0.0, start)]
        distance = {start: 0.0}
        parent: dict[tuple[int, ...], tuple[int, ...]] = {}
        expanded = 0
        while queue and expanded < 100_000:
            _, cost, node = heapq.heappop(queue)
            if cost > distance[node]:
                continue
            expanded += 1
            if node == goal:
                nodes = [node]
                while nodes[-1] != start:
                    nodes.append(parent[nodes[-1]])
                route = [a, *[point(n) for n in reversed(nodes)], b]
                simplified = [route[0]]
                i = 0
                while i < len(route) - 1:
                    j = len(route) - 1
                    while j > i + 1 and not geo.clear(route[i], route[j], radius, True):
                        j -= 1
                    simplified.append(route[j])
                    i = j
                return simplified[1:]
            for axis in range(3):
                for sign in (-1, 1):
                    values = list(node)
                    values[axis] += sign
                    neighbor = tuple(values)
                    if any(
                        n < 0 or n >= size
                        for n, size in zip(neighbor, shape, strict=True)
                    ):
                        continue
                    candidate = cost + cell
                    if candidate >= distance.get(neighbor, math.inf):
                        continue
                    if not geo.clear(point(node), point(neighbor), radius, True):
                        continue
                    distance[neighbor] = candidate
                    parent[neighbor] = node
                    heapq.heappush(
                        queue,
                        (
                            candidate + float(np.linalg.norm(point(neighbor) - b)),
                            candidate,
                            neighbor,
                        ),
                    )
    assert False, (
        f"trajectory_infeasible: connector {a.tolist()} -> {b.tolist()}, A* budgets exhausted"
    )


def bearing(delta: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    if np.linalg.norm(delta) < 1e-8:
        return fallback.copy()
    horizontal = np.linalg.norm(delta[:2])
    yaw = math.atan2(delta[1], delta[0]) if horizontal > 1e-8 else fallback[0]
    return np.array([yaw, math.atan2(delta[2], horizontal)])


@dataclass
class Trajectory:
    points: np.ndarray
    angles: np.ndarray
    durations: np.ndarray
    steps: np.ndarray
    continuous_transit: bool = False

    @property
    def duration(self) -> float:
        return float(self.durations.sum())

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            points=self.points,
            angles=self.angles,
            durations=self.durations,
            steps=self.steps,
            continuous_transit=self.continuous_transit,
        )

    @classmethod
    def read(cls, path: Path) -> "Trajectory":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                *(
                    data[key].copy()
                    for key in ("points", "angles", "durations", "steps")
                ),
                continuous_transit=bool(data.get("continuous_transit", False)),
            )

    def sample(self, times: np.ndarray) -> dict[str, np.ndarray]:
        ends = np.r_[0, np.cumsum(self.durations)]
        index = np.clip(
            np.searchsorted(ends, times, side="right") - 1, 0, len(self.durations) - 1
        )
        duration = self.durations[index]
        u = np.clip((times - ends[index]) / duration, 0, 1)
        s = 10 * u**3 - 15 * u**4 + 6 * u**5
        ds = (30 * u**2 - 60 * u**3 + 30 * u**4) / duration
        dds = (60 * u - 180 * u**2 + 120 * u**3) / duration**2
        delta = self.points[index + 1] - self.points[index]
        angle_delta = self.angles[index + 1] - self.angles[index]
        angles = self.angles[index] + s[:, None] * angle_delta
        rates, acceleration = ds[:, None] * angle_delta, dds[:, None] * angle_delta
        yaw, pitch = angles.T
        yd, pd = rates.T
        ydd, pdd = acceleration.T
        rotation = Rotation.from_euler("ZYX", np.c_[yaw, -pitch, np.zeros(len(times))])
        matrices = rotation.as_matrix()
        omega = np.c_[yd * np.sin(pitch), -pd, yd * np.cos(pitch)]
        alpha = np.c_[
            ydd * np.sin(pitch) + yd * np.cos(pitch) * pd,
            -pdd,
            ydd * np.cos(pitch) - yd * np.sin(pitch) * pd,
        ]
        poses = np.tile(np.eye(4), (len(times), 1, 1))
        poses[:, :3, :3] = matrices @ OPTICAL_TO_RIG
        position = self.points[index] + s[:, None] * delta
        velocity = ds[:, None] * delta
        linear_acceleration = dds[:, None] * delta
        if self.continuous_transit:
            # Monotone tangents avoid overshooting a coordinate at a corner.
            # Repeated positions retain zero velocity and exact stationary dwells.
            slopes = PchipInterpolator(ends, self.points).derivative()(ends)
            slopes[[0, -1]] = 0
            knots = np.stack([self.points, slopes, np.zeros_like(slopes)], axis=1)
            curve = BPoly.from_derivatives(ends, knots)
            clock = np.clip(times, ends[0], ends[-1])
            position, velocity, linear_acceleration = (
                curve(clock, nu=i) for i in range(3)
            )
        poses[:, :3, 3] = position
        return {
            "t_sim": times,
            "position": position,
            "orientation_wxyz": np.roll(rotation.as_quat(), 1, axis=1),
            "velocity_world": velocity,
            "acceleration_world": linear_acceleration,
            "angular_velocity_rig": omega,
            "angular_acceleration_rig": alpha,
            "T_world_camera_optical": poses,
            "camera_velocity_world": velocity,
            "camera_acceleration_world": linear_acceleration,
            "angular_velocity_optical": omega @ OPTICAL_TO_RIG,
            "angular_acceleration_optical": alpha @ OPTICAL_TO_RIG,
            "step_index": self.steps[index],
        }


def compile_trajectory(
    task: Task, episode: int, attempt: int
) -> tuple[Trajectory, dict[str, Any]]:
    data, geo, radius = task.data, task.geometry, task.radius
    variation, motion = data["variation"], data["motion"]

    def rng(component: int) -> np.random.Generator:
        return np.random.Generator(
            np.random.PCG64(
                np.random.SeedSequence(
                    [variation["base_seed"], episode, attempt, component]
                )
            )
        )

    start = np.asarray(data["start"]["position_m"], dtype=float).copy()
    r = variation["start_xy_radius_m"] * math.sqrt(rng(0).random())
    angle = rng(1).uniform(-math.pi, math.pi)
    start[:2] += r * np.array([math.cos(angle), math.sin(angle)])
    assert geo.clear(start, start, radius), "start intersects modeled geometry"
    for aperture in geo.data["apertures"]:
        local = (start - aperture["center"]) @ np.asarray(aperture["rotation"])
        assert not (
            abs(local[1]) <= aperture["half"][1] + radius
            and np.all(np.abs(local[[0, 2]]) < np.asarray(aperture["half"])[[0, 2]])
        ), "start inside passage slab"
    points = [start]
    steps: list[int] = []
    minimum_times: list[float] = []
    gaze: dict[int, np.ndarray] = {
        0: np.array([math.radians(data["start"]["yaw_deg"]), 0.0])
    }
    passage_segments = []

    def append(point: np.ndarray, step: int, minimum: float = 0.0) -> None:
        points.append(point)
        steps.append(step)
        minimum_times.append(minimum)

    for i, step in enumerate(data["steps"]):
        if step["type"] == "hold":
            append(points[-1].copy(), i, step["duration_s"])
            if "look_at" in step:
                gaze[len(points) - 1] = bearing(
                    target_point(step["look_at"], task.scene) - points[-1], np.zeros(2)
                )
            continue
        if step["type"] == "gate":
            aperture = next(
                a
                for a in geo.data["apertures"]
                if a["gate"] == step["gate"] and a["opening"] == step["opening"]
            )
            rotation = np.asarray(aperture["rotation"])
            half = np.asarray(aperture["half"])
            assert np.all(half[[0, 2]] > radius)
            offset = rng(100 + i).uniform(-1, 1, 2) * np.minimum(
                half[[0, 2]] - radius - 0.01, variation["crossing_offset_max_m"]
            )
            center = np.asarray(aperture["center"]) + rotation @ np.array(
                [offset[0], 0, offset[1]]
            )
            normal = rotation[:, 1] * (1 if step["direction"] == "forward" else -1)
            assert (
                min(motion["approach_distance_m"], motion["exit_distance_m"])
                > half[1] + radius
            )
            destination = center - normal * motion["approach_distance_m"]
        else:
            destination = np.asarray(step["position_m"], dtype=float)
        # A bounded intermediate displacement varies connectors without moving gates.
        middle = (points[-1] + destination) / 2 + rng(200 + i).uniform(
            -1, 1, 3
        ) * variation["connector_offset_max_m"]
        if (
            variation["connector_offset_max_m"]
            and geo.clear(points[-1], middle, radius, True)
            and geo.clear(middle, destination, radius, True)
        ):
            append(middle, i)
        for point in connect(points[-1], destination, geo, radius):
            if np.linalg.norm(point - points[-1]) > 1e-6:
                append(point, i)
        if step["type"] == "gate":
            gaze[len(points) - 1] = bearing(normal, np.zeros(2))
            append(center + normal * motion["exit_distance_m"], i)
            gaze[len(points) - 1] = bearing(normal, np.zeros(2))
            passage_segments.append(len(steps) - 1)
    append(points[-1].copy(), len(data["steps"]) - 1, 1.0)
    positions = np.asarray(points)
    angles = []
    for i, point in enumerate(positions):
        prior = angles[-1] if angles else np.zeros(2)
        direction = positions[min(i + 1, len(points) - 1)] - point
        if data["camera"]["orientation_mode"] == "look_through_next_gate":
            upcoming = next((j for j in passage_segments if j >= i), -1)
            if upcoming >= 0:
                direction = positions[upcoming + 1] - point
        value = gaze.get(i, bearing(direction, prior)).copy()
        if i not in gaze and i < len(points) - 2:
            value[0] += math.radians(
                rng(300 + i).uniform(
                    -variation["gaze_offset_max_deg"], variation["gaze_offset_max_deg"]
                )
            )
        if i:
            value[0] = (
                prior[0] + (value[0] - prior[0] + math.pi) % (2 * math.pi) - math.pi
            )
        angles.append(value)
    angles = np.asarray(angles)
    # Every connector is a straight quintic stop-to-stop segment: C2 at joins,
    # with an exact swept-box certificate (no sampled curvature approximation).
    distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    da = np.diff(angles, axis=0)
    angular = np.linalg.norm(da, axis=1)
    speed_scale = float(rng(2).uniform(*variation["speed_scale_range"]))
    durations = (
        np.maximum.reduce(
            [
                np.full(len(steps), 0.1),
                np.asarray(minimum_times),
                1.875 * distances / motion["max_speed_m_s"],
                np.sqrt(6 * distances / motion["max_acceleration_m_s2"]),
                np.cbrt(60 * distances / motion["max_jerk_m_s3"]),
                1.875 * angular / math.radians(motion["max_angular_speed_deg_s"]),
                np.sqrt(
                    (6 * angular + 3.6 * np.abs(da[:, 0] * da[:, 1]))
                    / math.radians(motion["max_angular_acceleration_deg_s2"])
                ),
            ]
        )
        / speed_scale
    )
    trajectory = Trajectory(
        positions, angles, durations, np.asarray(steps, dtype=np.int32)
    )
    hz = data["camera"]["capture_hz"]
    trajectory.durations[-1] += (
        math.ceil(trajectory.duration * hz) / hz - trajectory.duration
    )
    expected = [s for s in data["steps"] if s["type"] == "gate"]
    events = geo.score(positions, np.r_[0, np.cumsum(durations)], expected, radius)
    # Crossing times on a quintic segment require inverse progress, not linear time.
    from scipy.optimize import brentq

    starts = np.r_[0, np.cumsum(durations)]
    for event in events:
        index = next(
            j
            for j in passage_segments
            if data["steps"][steps[j]]["id"] == event["step_id"]
        )
        fraction = event["fraction"]
        u = brentq(
            lambda x, fraction=fraction: 10 * x**3 - 15 * x**4 + 6 * x**5 - fraction,
            0,
            1,
        )
        event["t_sim"] = float(starts[index] + u * durations[index])
        aperture = next(
            a
            for a in geo.data["apertures"]
            if a["gate"] == event["gate"] and a["opening"] == event["opening"]
        )
        depth = aperture["half"][1] + radius + 0.001
        fraction = (motion["approach_distance_m"] + depth) / (
            motion["approach_distance_m"] + motion["exit_distance_m"]
        )
        u = brentq(
            lambda x, fraction=fraction: 10 * x**3 - 15 * x**4 + 6 * x**5 - fraction,
            0,
            1,
        )
        event["exit_t_sim"] = float(starts[index] + u * durations[index])
    return trajectory, {
        "episode_index": episode,
        "attempt_index": attempt,
        "base_seed": variation["base_seed"],
        "rng": "PCG64/SeedSequence",
        "speed_scale": speed_scale,
        "duration_s": trajectory.duration,
        "events": events,
        "curve": "piecewise straight quintic smoothstep; C2 stop-to-stop connectors, nonzero speed through gate center",
        "clearance_radius_with_margin_m": radius,
    }


def dump_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
