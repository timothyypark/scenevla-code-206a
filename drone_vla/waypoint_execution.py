"""Turn image-anchored model predictions into a continuous world-frame reference."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from drone_vla.trajectory_validation import Geometry

HORIZONS = np.array([0.5, 1.0, 1.5])
CONTROL_DT = 0.02


def heading(quaternion: np.ndarray) -> float:
    """Heading of FLU body +X projected into the horizontal world plane."""
    axis = Rotation.from_quat(np.roll(quaternion, -1)).as_matrix()[:, 0]
    return float(np.arctan2(axis[1], axis[0]))


@dataclass(frozen=True)
class Snapshot:
    episode: str
    index: int
    stamp: float
    pose: np.ndarray  # world position, then Hamilton world-from-body WXYZ

    @property
    def yaw(self) -> float:
        return heading(self.pose[3:])


@dataclass(frozen=True)
class Reference:
    pose: np.ndarray  # world XYZ and unwrapped yaw
    velocity: np.ndarray  # world XYZ velocity and yaw rate


class Executor:
    def __init__(
        self,
        start: np.ndarray,
        geometry: Geometry,
        radius: float,
        time_scale: float = 1.0,
    ):
        self.hold = start.copy()
        self.geometry = geometry
        self.radius = radius
        self.time_scale = time_scale
        self.curve: Callable[..., np.ndarray] | None = None
        self.start = self.end = 0.0
        self.pending: Snapshot | None = None

    def sample(self, stamp: float) -> Reference:
        if self.curve is None or stamp >= self.end:
            return Reference(self.hold.copy(), np.zeros(4))
        t = max(0.0, stamp - self.start)
        return Reference(self.curve(t), self.curve(t, 1))

    def accept(
        self,
        episode: str,
        index: int,
        rows: np.ndarray,
        now: float,
        pose: np.ndarray,
        mode: str,
    ) -> str:
        """Install a whole plan atomically. A rejected reply preserves the current hold/plan."""
        snap = self.pending
        if snap is None or (episode, index) != (snap.episode, snap.index):
            return "superseded"
        self.pending = None
        if rows.shape != (3, 4) or not np.isfinite(rows).all():
            return "invalid waypoint array"
        age = now - snap.stamp if mode == "continuous" else 0.0
        remaining = (
            HORIZONS - age if mode == "continuous" else HORIZONS * self.time_scale
        )
        # A segment shorter than a control period cannot be executed.
        keep = remaining >= CONTROL_DT
        if not keep.any():
            return "expired"
        if mode != "continuous":
            yaw_error = np.angle(np.exp(1j * (heading(pose[3:]) - snap.yaw)))
            if np.linalg.norm(pose[:3] - snap.pose[:3]) > 0.15 or abs(
                yaw_error
            ) > np.deg2rad(15):
                return "hover moved since exposure"

        here = self.sample(now)
        points = rows[keep].copy()
        rotation = Rotation.from_euler("z", snap.yaw)
        points[:, :3] = snap.pose[:3] + rotation.apply(points[:, :3])
        points[:, 3] += snap.yaw
        values = np.vstack([here.pose, points])
        values[:, 3] = np.unwrap(values[:, 3])
        times = np.r_[0.0, remaining[keep]]
        derivatives = PchipInterpolator(times, values)(times, 1)
        derivatives[0], derivatives[-1] = here.velocity, 0
        curve = CubicHermiteSpline(times, values, derivatives)
        # Sample the path the controller will actually receive, including the
        # splice from the previous plan. Inflate clearance between samples by
        # the chord error bound a*dt²/8 for a twice differentiable segment.
        grid = np.unique(np.r_[np.arange(0, times[-1], CONTROL_DT), times])
        positions = curve(grid)[:, :3]
        velocity = curve(grid, 1)
        # Acceleration is linear inside each cubic and can jump at a knot.
        acceleration = curve(np.r_[times, np.nextafter(times[1:], -np.inf)], 2)
        if (
            np.linalg.norm(velocity[:, :3], axis=1).max() > 1.25
            or np.linalg.norm(acceleration[:, :3], axis=1).max() > 4.0
            or np.abs(velocity[:, 3]).max() > 1.5
        ):
            return "motion limit"
        margin = self.radius + 4 * CONTROL_DT**2 / 8
        if not all(self.geometry.clear(a, b, margin) for a, b in pairwise(positions)):
            return "obstructed reference"
        self.start, self.end = now, float(now + times[-1])
        self.hold, self.curve = values[-1], curve
        return "accepted"
