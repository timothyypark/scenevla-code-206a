"""Find a clear approach and a reachable terminal camera view for each published start."""

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from docs.vla.evidence.warehouse_prisms.course import (
    PHOTO_LAYOUT,
    PROTOCOL,
    RADIUS,
    STUDY,
    VERIFY,
    geometry,
    read,
    scene,
)
from drone_vla.flight_validation import visible
from drone_vla.missions import Mission
from drone_vla.trajectory import OPTICAL_TO_RIG, dump_json


def viewpoint(
    position: np.ndarray, yaw: float, pitch: float, target: dict, mission: Mission
) -> tuple[bool, float]:
    camera = np.eye(4)
    camera[:3, 3] = position
    camera[:3, :3] = (
        Rotation.from_euler("z", yaw).as_matrix()
        @ Rotation.from_euler("y", -pitch, degrees=True).as_matrix()
        @ OPTICAL_TO_RIG
    )
    return visible(camera, target, mission)


def main() -> None:
    assert PHOTO_LAYOUT
    geo = geometry()
    mission = Mission(
        {
            "camera": {"resolution": [640, 360], "hfov_deg": 90},
            "attention": {"center_margin_fraction": 0.08},
        },
        scene(),
        geo,
        {},
    )
    objects = {k["id"]: k for k in read(STUDY / "scene_graph.json")["objects"]}
    evidence = {}
    for trial in read(PROTOCOL):
        start = np.array(trial["start"][:3])
        route = [start]
        if trial["opening"]:
            fixture = read(VERIFY / (trial["opening"] + ".json"))
            track = np.array(fixture["world_xyz_yaw"])[:, :3]
            assert geo.clear(start, track[0], RADIUS, forbid_passages=True)
            route += [track[0], track[-1]]
            assert (
                len(
                    geo.score(
                        track,
                        np.arange(len(track)),
                        fixture["expected_passages"],
                        RADIUS,
                    )
                )
                == 1
            )
        record = {"opening": trial["opening"], "route_xyz_m": route}
        if trial["target"]:
            obj = objects[
                "christmas_dog" if trial["target"] == "dog" else "christmas_dino"
            ]
            center = np.array(obj["position"])
            target = {
                "center": center,
                "half": np.array(obj["extent"]) / 2,
                "name": obj["id"],
            }
            origin = route[-1]
            # Prefer a clear turn in place after exiting, then consider nearby stopping poses.
            candidates = [
                origin,
                *[
                    np.array(x)
                    for x in product(
                        np.arange(-2.3, 2.4, 0.25),
                        np.arange(-2, 2.1, 0.25),
                        [0.65, 0.88, 1.15, 1.5, 1.75],
                    )
                ],
            ]
            for stop in sorted(candidates, key=lambda x: np.linalg.norm(x - origin)):
                delta = center - stop
                horizontal = np.linalg.norm(delta[:2])
                if (
                    trial["task"] == "approach_dog"
                    and horizontal > np.linalg.norm((center - start)[:2]) - 0.15
                ):
                    continue
                if trial["task"] == "observe_above" and np.arctan2(
                    -delta[2], horizontal
                ) < np.deg2rad(20):
                    continue
                if not geo.clear(origin, stop, RADIUS, forbid_passages=True):
                    continue
                yaw = float(np.arctan2(delta[1], delta[0]))
                centered, fraction = viewpoint(
                    stop, yaw, trial["pitch"], target, mission
                )
                if centered and fraction >= 0.5:
                    route.append(stop)
                    record.update(final_yaw_rad=yaw, visible_fraction=fraction)
                    break
            assert "final_yaw_rad" in record, trial["task"]
            if trial["task"] == "find_dog":
                assert not viewpoint(
                    start, trial["start"][3], trial["pitch"], target, mission
                )[0]
        record["route_xyz_m"] = [p.tolist() for p in route]
        evidence[trial["task"]] = record
    dump_json(VERIFY / "task_routes.json", evidence)


if __name__ == "__main__":
    main()
