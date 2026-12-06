"""CPU geometry certificates and directed opening events for camera trajectories."""

import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from drone_vla.gates import bounds, colliders, inspect_asset, transform, usd_modules
from drone_vla.scene import Scene


@dataclass
class Geometry:
    data: dict[str, Any]

    def __post_init__(self) -> None:
        self.centers = np.asarray([box["center"] for box in self.data["boxes"]])
        self.rotations = np.asarray([box["rotation"] for box in self.data["boxes"]])
        self.half = np.asarray([box["half"] for box in self.data["boxes"]])
        self.lower = np.asarray(self.data["lower"])
        self.upper = np.asarray(self.data["upper"])

    @classmethod
    def from_scene(cls, scene: Scene) -> "Geometry":
        usd, _, _, _ = usd_modules()
        assert scene.gates is not None
        stage = usd.Stage.CreateInMemory()
        scene.compose_geometry(stage)
        asset = inspect_asset()
        boxes: list[dict[str, Any]] = []
        apertures: list[dict[str, Any]] = []
        groups = [("/World/Objects", np.eye(4))]
        for gate in scene.gates.gates:
            if not gate.enabled:
                continue
            groups.append((gate.prim_path, gate.matrix))
            for opening, low, high in zip(
                ("lower", "upper"),
                asset["flight_corridor_mins"],
                asset["flight_corridor_maxs"],
                strict=True,
            ):
                lo, hi = np.asarray(low), np.asarray(high)
                center = (lo + hi) / 2
                apertures.append(
                    {
                        "gate": gate.number,
                        "gate_id": gate.id,
                        "opening": opening,
                        "center": transform(center[None], gate.matrix)[0].tolist(),
                        "rotation": gate.matrix[:3, :3].tolist(),
                        "half": ((hi - lo) / 2).tolist(),
                    }
                )
        for path, matrix in groups:
            for name, points in colliders(stage.GetPrimAtPath(path)).items():
                lo, hi = bounds(transform(points, np.linalg.inv(matrix)))
                boxes.append(
                    {
                        "name": name,
                        "center": transform(((lo + hi) / 2)[None], matrix)[0].tolist(),
                        "rotation": matrix[:3, :3].tolist(),
                        "half": ((hi - lo) / 2).tolist(),
                    }
                )
        size = np.asarray(scene.settings["net_dimensions_m"])
        return cls(
            {
                "boxes": boxes,
                "apertures": apertures,
                "lower": [-size[0] / 2, -size[1] / 2, 0],
                "upper": [size[0] / 2, size[1] / 2, size[2]],
                "scope": "Conservative per-solid boxes and net boundary; unmodeled splat geometry is not certified",
                "gate_report": scene.gate_report,
            }
        )

    def crossings(
        self, a: np.ndarray, b: np.ndarray, inset: float = 0
    ) -> list[dict[str, Any]]:
        hits = []
        for opening in self.data["apertures"]:
            rotation, center = (
                np.asarray(opening["rotation"]),
                np.asarray(opening["center"]),
            )
            p, q = (a - center) @ rotation, (b - center) @ rotation
            if p[1] * q[1] > 0 or abs(q[1] - p[1]) < 1e-10:
                continue
            fraction = -p[1] / (q[1] - p[1])
            hit = p + fraction * (q - p)
            half = np.asarray(opening["half"])
            if 0 <= fraction <= 1 and np.all(
                np.abs(hit[[0, 2]]) <= half[[0, 2]] - inset
            ):
                hits.append(
                    {
                        "gate": opening["gate"],
                        "gate_id": opening["gate_id"],
                        "opening": opening["opening"],
                        "direction": "forward" if q[1] > p[1] else "reverse",
                        "fraction": float(fraction),
                        "position": (a + fraction * (b - a)).tolist(),
                    }
                )
        return sorted(hits, key=lambda h: h["fraction"])

    def clear(
        self, a: np.ndarray, b: np.ndarray, radius: float, forbid_passages: bool = False
    ) -> bool:
        if np.any(np.minimum(a, b) <= self.lower + radius) or np.any(
            np.maximum(a, b) >= self.upper - radius
        ):
            return False
        p = np.einsum("ni,nij->nj", a - self.centers, self.rotations)
        d = np.einsum("i,nij->nj", b - a, self.rotations)
        half = self.half + radius
        parallel = np.abs(d) < 1e-12
        denominator = np.where(parallel, 1, d)
        t0, t1 = (-half - p) / denominator, (half - p) / denominator
        entry = np.where(parallel, -np.inf, np.minimum(t0, t1)).max(axis=1)
        leave = np.where(parallel, np.inf, np.maximum(t0, t1)).min(axis=1)
        excluded = np.any(parallel & (np.abs(p) > half), axis=1)
        blocked = (~excluded) & (np.maximum(entry, 0) <= np.minimum(leave, 1))
        return not bool(blocked.any()) and (
            not forbid_passages or not self.crossings(a, b)
        )

    def score(
        self,
        points: np.ndarray,
        times: np.ndarray,
        expected: list[dict[str, Any]],
        radius: float,
    ) -> list[dict[str, Any]]:
        """Score a swept trace with entry/exit depth, repeated visits and hysteresis."""
        return list(self.passages(points, times, expected, radius))

    def passages(
        self,
        points: np.ndarray,
        times: np.ndarray,
        expected: list[dict[str, Any]],
        radius: float,
    ) -> Iterator[dict[str, Any]]:
        """Yield each verified exit, including those before a later mission failure."""
        count = 0
        pending: dict[str, Any] = {}
        armed: dict[tuple[int, str], int] = {}
        for i, (a, b) in enumerate(itertools.pairwise(points)):
            assert self.clear(a, b, radius), f"clearance_violation at interval {i}"
            for opening in self.data["apertures"]:
                key = (opening["gate"], opening["opening"])
                rotation = np.asarray(opening["rotation"])
                p, q = (
                    (a - opening["center"]) @ rotation,
                    (b - opening["center"]) @ rotation,
                )
                depth = opening["half"][1] + radius + 0.001
                if abs(p[1]) > depth:
                    armed[key] = 1 if p[1] > 0 else -1
                if pending and pending["key"] == key:
                    direction = pending["sign"]
                    if direction * q[1] > depth:
                        event = pending["event"]
                        event["exit_t_sim"] = float(times[i + 1])
                        event["step_id"] = expected[count]["id"]
                        count += 1
                        yield event
                        pending = {}
                for hit in self.crossings(a, b, radius):
                    if (hit["gate"], hit["opening"]) != key:
                        continue
                    direction = 1 if hit["direction"] == "forward" else -1
                    if armed.get(key) != -direction:
                        continue
                    assert not pending, (
                        "unexpected_crossing before exiting previous opening"
                    )
                    assert count < len(expected), (
                        "unexpected_crossing after task complete"
                    )
                    target = expected[count]
                    assert all(
                        hit[k] == target[k] for k in ("gate", "opening", "direction")
                    ), f"unexpected_crossing: {hit}, expected {target}"
                    hit["t_sim"] = float(
                        times[i] + hit["fraction"] * (times[i + 1] - times[i])
                    )
                    pending = {"key": key, "sign": direction, "event": hit}
                    armed.pop(key, None)
                    # A coarse interval can enter, cross and exit at once.
                    if direction * q[1] > depth:
                        hit.update(exit_t_sim=float(times[i + 1]), step_id=target["id"])
                        count += 1
                        yield hit
                        pending = {}
        assert not pending and count == len(expected), (
            f"incomplete crossings: {count}/{len(expected)}"
        )
