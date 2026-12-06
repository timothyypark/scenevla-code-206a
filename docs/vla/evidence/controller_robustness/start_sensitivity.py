"""Swap recorded and first live observations to measure initial plan sensitivity."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from drone_vla.flight_media import recorded_images
from drone_vla.policy_worker import PolicyWorker
from drone_vla.synthetic_recording import states
from drone_vla.trajectory import dump_json
from drone_vla.waypoint_execution import Snapshot
from drone_vla.waypoint_policy import policy_arguments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flights", type=Path)
    parser.add_argument("output", type=Path)
    policy_arguments(parser)
    parser.set_defaults(backend="openvla")
    args = parser.parse_args()
    assert args.backend == "openvla"
    args.output.mkdir(exist_ok=False, parents=True)
    results = []
    with PolicyWorker.start(args, args.output / "requests") as worker:
        index = 0
        for trial in json.loads((args.flights / "protocol.json").read_text()):
            physx = Path(trial["source"]) / "physx"
            state = states(physx)
            ref_pose = np.r_[state["position"][0], state["orientation_wxyz"][0]]
            rows = list(
                map(json.loads, (physx / "frames.jsonl").read_text().splitlines())
            )
            assert rows[0]["tick"] == state["tick"][0] == 0
            ref_image = next(recorded_images(physx, rows))
            live = args.flights / trial["episode"] / "requests"
            request = json.loads((live / "000000.request.json").read_text())
            assert request["instruction"] == trial["instruction"]
            live_pose = np.array(request["pose"])
            live_image = cv2.imread(str(live / "000000.png"))
            assert live_image is not None
            actions = {}
            for name, image, pose in [
                ("original", ref_image, ref_pose),
                ("swap_image", live_image, ref_pose),
                ("swap_pose", ref_image, live_pose),
                ("both_live", live_image, live_pose),
            ]:
                snap = Snapshot(trial["episode"], index, 0, pose)
                worker.submit(
                    snap,
                    cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                    trial["instruction"],
                    0,
                )
                deadline = time.monotonic() + args.timeout
                while (reply := worker.poll(index)) is None:
                    assert time.monotonic() < deadline, "Model timeout"
                    time.sleep(0.01)
                assert reply["episode"] == trial["episode"] and reply["index"] == index
                actions[name] = np.asarray(reply["rows"])
                index += 1
            actual = json.loads((live / "000000.reply.json").read_text())["rows"]
            # The replay of both live inputs is a control for this diagnostic.
            assert np.allclose(actions["both_live"], actual, atol=1e-6, rtol=0)
            orientation = Rotation.from_quat(
                np.roll([ref_pose[3:], live_pose[3:]], -1, axis=1)
            )
            changes = {}
            for name in ("swap_image", "swap_pose", "both_live"):
                delta = actions[name][-1] - actions["original"][-1]
                changes[name] = {
                    "position_cm": float(100 * np.linalg.norm(delta[:3])),
                    "yaw_deg": float(np.rad2deg(abs(np.angle(np.exp(1j * delta[3]))))),
                }
            results.append(
                {
                    "task": trial["task"],
                    "episode": trial["episode"],
                    "seed": trial["seed"],
                    "exposure_position_shift_cm": float(
                        100 * np.linalg.norm(live_pose[:3] - ref_pose[:3])
                    ),
                    "exposure_rotation_shift_deg": float(
                        np.rad2deg((orientation[0].inv() * orientation[1]).magnitude())
                    ),
                    "plan_change_at_1_5s": changes,
                }
            )
    dump_json(args.output / "sensitivity.json", results)


if __name__ == "__main__":
    main()
