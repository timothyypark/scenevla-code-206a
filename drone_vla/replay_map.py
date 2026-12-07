"""Draw the released scene graph and achieved flight trace in a shared world-XY frame."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class FlightTrack:
    time: np.ndarray
    position: np.ndarray
    yaw: np.ndarray

    @classmethod
    def read(cls, folder: Path) -> "FlightTrack":
        rows = json.loads((folder / "trace.json").read_text())
        time = np.array([row["t"] for row in rows])
        assert len(time) and np.all(np.diff(time) > 0)
        w, x, y, z = np.array([row["q"] for row in rows]).T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return cls(time, np.array([row["p"] for row in rows]), yaw)

    def index(self, seconds: float) -> int:
        return max(0, int(self.time.searchsorted(seconds + 1e-7, side="right")) - 1)


def label(image: np.ndarray, text: str, origin: tuple[int, int], scale: float) -> None:
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (16, 24, 29),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (250, 252, 252),
        1,
        cv2.LINE_AA,
    )


class ReplayMap:
    """Use equal XY scale and the same bounds for all lanes in a comparison."""

    background: np.ndarray
    origin: np.ndarray
    scale: float
    tracks: list[FlightTrack]
    paths: list[np.ndarray]
    labels: list[tuple[str, tuple[int, int]]]

    def __init__(
        self, graph: dict, tracks: list[FlightTrack], width: int, height: int
    ) -> None:
        self.tracks = tracks
        shapes = []
        for obj in graph["objects"]:
            center = np.array(obj["position"][:2])
            corners = (
                np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
                * np.array(obj["extent"][:2])
                / 2
            )
            yaw = obj["yaw"] or 0
            c, s = np.cos(yaw), np.sin(yaw)
            shapes.append(center + corners @ np.array([[c, s], [-s, c]]))
        points = np.vstack([*shapes, *(track.position[:, :2] for track in tracks)])
        low, high = points.min(axis=0), points.max(axis=0)
        self.scale = float(
            min((width - 32) / (high[0] - low[0]), (height - 44) / (high[1] - low[1]))
        )
        self.origin = np.array([width / 2, height / 2 + 1]) - (high + low) / 2 * [
            self.scale,
            -self.scale,
        ]
        self.background = np.full((height, width, 3), (37, 30, 21), np.uint8)
        for axis in (0, 1):
            for meter in range(
                int(np.floor(low[axis])) - 1, int(np.ceil(high[axis])) + 2
            ):
                pixel = self.pixels(np.array([meter, meter]))[axis]
                line = (
                    ((pixel, 0), (pixel, height))
                    if axis == 0
                    else ((0, pixel), (width, pixel))
                )
                cv2.line(self.background, *line, (57, 51, 42), 1)
        self.labels = []
        for obj, corners in zip(graph["objects"], shapes, strict=True):
            gate = obj["id"].startswith("stacked_")
            name = (
                f"Gate {int(obj['id'].split('_')[-1])}"
                if gate
                else obj["id"].removeprefix("christmas_").title()
            )
            contour = self.pixels(corners)
            cv2.fillConvexPoly(
                self.background, contour, (65, 73, 90) if gate else (60, 76, 52)
            )
            cv2.polylines(
                self.background,
                [contour],
                True,
                (110, 173, 229) if gate else (141, 178, 138),
                1,
                cv2.LINE_AA,
            )
            x, y = self.pixels(np.array(obj["position"][:2]))
            self.labels.append(
                (name, (max(3, min(int(x) + 4, width - 43)), max(23, int(y) - 4)))
            )
        # Upper and lower apertures coincide in XY. Draw their actual width across the normal.
        for opening in graph["portals"]:
            angle = opening["yaw"]
            half = np.array([-np.sin(angle), np.cos(angle)]) * opening["width_m"] / 2
            center = np.array(opening["center"][:2])
            cv2.line(
                self.background,
                self.pixels(center - half).tolist(),
                self.pixels(center + half).tolist(),
                (124, 197, 255),
                2,
                cv2.LINE_AA,
            )
        label(self.background, "MAP   +Y up", (5, 13), 0.35)
        bar = round(self.scale)
        cv2.line(
            self.background, (6, height - 8), (6 + bar, height - 8), (195, 195, 195), 2
        )
        label(self.background, "1 m", (10 + bar, height - 5), 0.33)
        self.paths = [self.pixels(track.position[:, :2]) for track in tracks]

    def pixels(self, xy: np.ndarray) -> np.ndarray:
        return np.rint(self.origin + xy * [self.scale, -self.scale]).astype(np.int32)

    def frame(self, lane: int, seconds: float) -> np.ndarray:
        track = self.tracks[lane]
        i = track.index(seconds)
        path = self.paths[lane]
        panel = self.background.copy()
        cv2.polylines(panel, [path[: i + 1]], False, (231, 210, 96), 2, cv2.LINE_AA)
        cv2.circle(panel, path[0], 3, (246, 240, 222), 1, cv2.LINE_AA)
        for name, point in self.labels:
            label(panel, name, point, 0.36)
        direction = np.array([np.cos(track.yaw[i]), -np.sin(track.yaw[i])])
        across = np.array([-direction[1], direction[0]])
        marker = path[i] + [
            7 * direction,
            -5 * direction + 4 * across,
            -5 * direction - 4 * across,
        ]
        marker = np.rint(marker).astype(np.int32)
        cv2.fillConvexPoly(panel, marker, (243, 248, 254), cv2.LINE_AA)
        cv2.polylines(panel, [marker], True, (60, 53, 42), 1, cv2.LINE_AA)
        label(
            panel,
            f"z {track.position[i, 2]:.2f} m",
            (panel.shape[1] - 67, panel.shape[0] - 5),
            0.34,
        )
        cv2.rectangle(
            panel, (0, 0), (panel.shape[1] - 1, panel.shape[0] - 1), (102, 108, 112), 1
        )
        return panel
