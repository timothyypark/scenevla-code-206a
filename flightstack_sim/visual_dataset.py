"""Seeded appearance profiles and offline projected labels; never control inputs."""

from dataclasses import asdict, dataclass

import numpy as np

from flightstack_sim.scoring import Course


@dataclass(frozen=True)
class Appearance:
    seed: int
    index: int
    ground_rgb: list[float]


def appearance(seed: int, stamp: float, interval: float) -> Appearance:
    """Frame-rate independent profiles: identical seed/time bucket is identical."""
    if (
        seed < 0
        or not np.isfinite([stamp, interval]).all()
        or stamp < 0
        or interval <= 0
    ):
        raise ValueError("Visual seed/time must be nonnegative and interval positive")
    index = int(np.floor(stamp / interval))
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    return Appearance(
        seed,
        index,
        rng.uniform(0.05, 0.65, 3).tolist(),
    )


def appearance_dict(profile: Appearance | None) -> dict:
    return (
        {"enabled": False} if profile is None else {"enabled": True, **asdict(profile)}
    )


def project_gates(
    course: Course,
    world_from_camera: np.ndarray,
    k: np.ndarray,
    width: int,
    height: int,
    near: float = 0.1,
) -> list[dict]:
    """Project physical apertures; FOV overlap never claims occlusion visibility."""
    camera_from_world = np.linalg.inv(world_from_camera)
    seen: set[tuple] = set()
    labels = []
    for index, (centre, normal, name) in enumerate(
        zip(course.centres, course.normals, course.names, strict=True)
    ):
        centre, normal = np.asarray(centre).reshape(3), np.asarray(normal).reshape(3)
        key = tuple(np.round(centre, 6))
        if index in course.virtual or key in seen:
            continue
        seen.add(key)
        left = np.array([-normal[1], normal[0], 0.0])
        half_width, half_height = course.inner
        corners = np.array(
            [
                centre
                + side * half_width * left
                + np.array([0.0, 0.0, up * half_height])
                for side, up in [(-1, 1), (1, 1), (1, -1), (-1, -1)]
            ]
        )
        camera = (camera_from_world[:3, :3] @ corners.T).T + camera_from_world[:3, 3]
        positive = camera[:, 2] > near
        pixels = np.full((4, 2), np.nan)
        pixels[positive] = (k @ camera[positive].T).T[:, :2] / camera[positive, 2, None]
        inside = (
            positive
            & (pixels[:, 0] >= 0)
            & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < height)
        )
        bbox = clipped = None
        overlap = False
        if positive.all():
            low, high = pixels.min(axis=0), pixels.max(axis=0)
            bbox = [*low.tolist(), *high.tolist()]
            clipped = [
                float(np.clip(low[0], 0, width)),
                float(np.clip(low[1], 0, height)),
                float(np.clip(high[0], 0, width)),
                float(np.clip(high[1], 0, height)),
            ]
            overlap = bool(
                high[0] > 0 and high[1] > 0 and low[0] < width and low[1] < height
            )
        labels.append(
            {
                "gate_id": str(name),
                "map_index": index,
                "corners_world": corners.tolist(),
                "corners_px": [
                    p.tolist() if good else None
                    for p, good in zip(pixels, positive, strict=True)
                ],
                "depth_m": camera[:, 2].tolist(),
                "corner_in_frame": inside.tolist(),
                "all_corners_positive_depth": bool(positive.all()),
                "all_corners_in_frame": bool(inside.all()),
                "bbox_xyxy": bbox,
                "bbox_clipped_xyxy": clipped,
                "bbox_overlaps_image": overlap,
                "clipped": bool(positive.all() and not inside.all()),
                "visibility_scope": "geometric_only",
                "occlusion_verified": False,
            }
        )
    return labels
