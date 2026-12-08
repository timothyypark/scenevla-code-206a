"""Probe whether earlier observed positions change Codex's before/after-gate plan."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from drone_vla.waypoint_policy import (
    atomic_json,
    codex_prediction,
    scene_map,
    with_gate_history,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="gpt-6.2-sol")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path("outputs/waypoint_validation/controller-all-codex")
    graph = scene_map(Path("outputs/datasets/controller_scene_waypoints_1000_v1"))
    portal = next(p for p in graph["portals"] if p["id"] == "stacked_01.lower_opening")
    center = np.array(portal["center"][:2])
    axis = np.array([np.cos(portal["yaw"]), np.sin(portal["yaw"])])
    rows = []
    for flight in json.loads((root / "scores.json").read_text()):
        if flight["task"] != "gate_pass":
            continue
        folder = root / flight["episode"] / "requests"
        requests = [
            json.loads(p.read_text()) for p in sorted(folder.glob("*.request.json"))
        ]
        # Use the scorer only to select two labeled frames, never in a prompt.
        passage = flight["codex"]["passages"][0]
        before = next(
            r for r in requests if r["index"] > 0 and r["stamp"] < passage["t_sim"]
        )
        after = next(r for r in requests if r["stamp"] > passage["exit_t_sim"])
        direction = axis * np.sign((center - requests[0]["pose"][:2]) @ axis)
        for phase, req in (("before", before), ("after", after)):
            i = req["index"]
            earlier = [r["pose"][:3] for r in requests[:i]]
            for history in (False, True) if flight["seed"] == 43 else (True, False):
                dest = args.output / f"{flight['seed']}-{phase}-{int(history)}.json"
                if not dest.is_file():
                    observation = with_gate_history(req, earlier) if history else req
                    plan = codex_prediction(
                        observation,
                        folder / f"{i:06}.png",
                        graph,
                        args.model,
                        60,
                        "calibrated",
                    )
                    atomic_json(
                        dest,
                        {
                            "model": args.model,
                            "episode": flight["episode"],
                            "index": i,
                            "history": history,
                            "plan": plan.tolist(),
                        },
                    )
                reply = json.loads(dest.read_text())
                assert (
                    reply["episode"] == flight["episode"]
                    and reply["index"] == i
                    and reply["history"] == history
                )
                assert reply.get("model", "gpt-6.2-sol") == args.model, dest
                plan = np.array(reply["plan"])
                attitude = Rotation.from_quat(np.roll(req["pose"][3:], -1))
                body_x = attitude.as_matrix()[:, 0]
                yaw = np.arctan2(body_x[1], body_x[0])
                world_step = Rotation.from_euler("z", yaw).apply(plan[-1, :3])
                rows.append(
                    {
                        "seed": flight["seed"],
                        "phase": phase,
                        "index": i,
                        "with_history": history,
                        "signed_distance_from_plane_cm": round(
                            100 * (np.array(req["pose"][:2]) - center) @ direction, 2
                        ),
                        "command_along_entry_to_exit_cm": round(
                            100 * world_step[:2] @ direction, 2
                        ),
                        "command_translation_cm": round(
                            float(100 * np.linalg.norm(world_step)), 2
                        ),
                        "command_yaw_deg": round(float(np.rad2deg(plan[-1, 3])), 2),
                    }
                )
    assert len(rows) == 8
    with (args.output / "gate-history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
