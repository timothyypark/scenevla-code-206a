"""Score truth traces independently of the reference's estimated gate progress."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass
class Course:
    centres: Array
    normals: Array
    names: list[str]
    virtual: set[int]
    inner: Array
    outer: Array
    obstacles: list[dict]
    depth: float = 0.1

    @classmethod
    def read(cls, path: Path, laps: int = 2) -> "Course":
        data = yaml.safe_load(path.read_text())
        if isinstance(data["gates"], list):
            # Expand the declared mission independently of reference progress.
            # The timing line coincides with the first frame; that crossing
            # finishes one lap and starts the next, so omit a repeated target.
            gates = []
            for gate in data["gates"] * laps:
                if (
                    gates
                    and np.allclose(gates[-1]["center"], gate["center"], atol=1e-6, rtol=0)
                    and abs(
                        np.arctan2(
                            np.sin(gates[-1]["yaw"] - gate["yaw"]),
                            np.cos(gates[-1]["yaw"] - gate["yaw"]),
                        )
                    )
                    < 1e-6
                ):
                    continue
                gates.append(gate)
            centres = np.array([g["center"] for g in gates], dtype=float)
            normals = np.array([g["normal"] for g in gates], dtype=float)
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            virtual = {
                i
                for i, g in enumerate(gates)
                if not g.get("landmark", True)
                and not any(
                    landmark.get("landmark", True) and np.allclose(g["center"], landmark["center"], atol=1e-6, rtol=0)
                    for landmark in gates
                )
            }
            size = data["gate"]
            return cls(
                centres,
                normals,
                [str(g["id"]) for g in gates],
                virtual,
                np.array([size["inner_width"], size["inner_height"]]) / 2,
                np.array([size["outer_width"], size["outer_height"]]) / 2,
                data.get("obstacles", []),
                float(size["depth"]),
            )
        gates = list(data["gates"].values())
        centres = np.array([g["pos"] for g in gates], dtype=float)
        centres[:, 2] += 1.35  # map schema stores gate bases
        yaw = np.array([g["yaw"] for g in gates])
        return cls(
            centres,
            np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros(len(gates)))),
            [g["id"] for g in gates],
            {i for i, g in enumerate(gates) if g.get("virtual", False)},
            np.array([data["gate_inner_half_width"], data["gate_inner_half_height"]]),
            np.array([data["gate_outer_half_width"], data["gate_outer_half_height"]]),
            data.get("obstacles", []),
        )


def segments_hit_box(a: Array, b: Array, low: Array, high: Array) -> NDArray[np.bool_]:
    """Slab intersection of every swept segment with an axis-aligned box."""
    delta = b - a
    parallel = np.abs(delta) < 1e-12
    reciprocal = np.divide(1.0, delta, out=np.zeros_like(delta), where=~parallel)
    first, last = (low - a) * reciprocal, (high - a) * reciprocal
    enter, leave = np.minimum(first, last), np.maximum(first, last)
    enter[parallel], leave[parallel] = -np.inf, np.inf
    outside = np.any(parallel & ((a < low) | (a > high)), axis=1)
    return (~outside) & (np.maximum(0, enter.max(axis=1)) <= np.minimum(1, leave.min(axis=1)))


def score(course: Course, t: Array, positions: Array, radius: float = 0.25) -> dict:
    """Directed swept-aperture credit, conservative frame and pillar collisions.

    The vehicle is bounded by a sphere; frame boxes are expanded by its radius.
    Gate depth comes from the canonical map (0.10 m prior for archived maps).
    The repeated map describes a two-lap split-S exercise, not the
    alternative-opening competition rules.
    """
    if not 0 <= radius < float(np.min(course.inner)):
        raise ValueError("Vehicle radius must fit through the opening")
    events: list[dict] = []
    collisions: list[str] = []
    next_sample = 0.0
    physical_seen: set[tuple] = set()
    for index in range(len(course.centres)):
        centre, normal = course.centres[index, :], course.normals[index, :]
        lateral = np.array([-normal[1], normal[0], 0.0])
        local = np.column_stack(
            (
                (positions - centre) @ normal,
                (positions - centre) @ lateral,
                positions[:, 2] - centre[2],
            )
        )
        directed = np.flatnonzero((local[:-1, 0] < 0) & (local[1:, 0] >= 0))
        for k in directed:
            fraction = -local[k, 0] / (local[k + 1, 0] - local[k, 0])
            crossing = local[k] + fraction * (local[k + 1] - local[k])
            if k + fraction < next_sample:
                continue
            clearance = float(np.min(course.inner - np.abs(crossing[1:])))
            if index in course.virtual or clearance > radius:
                events.append(
                    {
                        "target": index + 1,
                        "name": course.names[index],
                        "time_s": float(t[k] + fraction * (t[k + 1] - t[k])),
                        "centre_clearance_m": clearance,
                        "virtual": index in course.virtual,
                    }
                )
                next_sample = k + fraction + 1e-9
                break
        else:
            # Never credit a later gate when an earlier gate was missed.
            next_sample = float("inf")

        key = tuple(np.round(np.r_[centre, np.abs(normal)], 5))
        if index in course.virtual or key in physical_seen:
            continue
        physical_seen.add(key)
        iw, ih = course.inner
        ow, oh = course.outer
        depth = course.depth / 2
        bars = [
            ([-depth, -ow, -oh], [depth, -iw, oh]),
            ([-depth, iw, -oh], [depth, ow, oh]),
            ([-depth, -iw, -oh], [depth, iw, -ih]),
            ([-depth, -iw, ih], [depth, iw, oh]),
        ]
        if any(
            np.any(segments_hit_box(local[:-1], local[1:], np.array(lo) - radius, np.array(hi) + radius))
            for lo, hi in bars
        ):
            collisions.append(course.names[index])

    # Clip each segment to the pillar's expanded vertical interval, then find
    # the closest point of its XY projection (including endpoints).
    for obstacle in course.obstacles:
        centre = np.asarray(obstacle["pos"])
        a, b = positions[:-1], positions[1:]
        dz = b[:, 2] - a[:, 2]
        parallel = np.abs(dz) < 1e-12
        inv = np.divide(1.0, dz, out=np.zeros_like(dz), where=~parallel)
        zlo, zhi = centre[2] - radius, centre[2] + obstacle["height"] + radius
        u, v = (zlo - a[:, 2]) * inv, (zhi - a[:, 2]) * inv
        lo, hi = np.maximum(0, np.minimum(u, v)), np.minimum(1, np.maximum(u, v))
        lo[parallel], hi[parallel] = 0, 1
        valid = (lo <= hi) & (~parallel | ((a[:, 2] >= zlo) & (a[:, 2] <= zhi)))
        p = a[:, :2] + lo[:, None] * (b[:, :2] - a[:, :2]) - centre[:2]
        d = (hi - lo)[:, None] * (b[:, :2] - a[:, :2])
        f = np.clip(-np.sum(p * d, axis=1) / np.maximum(np.sum(d * d, axis=1), 1e-12), 0, 1)
        distance = np.linalg.norm(p + f[:, None] * d, axis=1)
        if np.any(valid & (distance <= obstacle["radius"] + radius)):
            collisions.append(obstacle["id"])
    if np.any(positions[:, 2] <= radius):
        collisions.append("ground")
    clearances = [e["centre_clearance_m"] - radius for e in events if not e["virtual"]]
    return {
        "passed": len(events) == len(course.centres) and not collisions,
        "targets_passed": len(events),
        "targets_required": len(course.centres),
        "physical_passes": sum(not e["virtual"] for e in events),
        "minimum_body_clearance_m": min(clearances) if clearances else None,
        "collisions": collisions,
        "crossings": events,
        "vehicle_radius_m": radius,
    }
