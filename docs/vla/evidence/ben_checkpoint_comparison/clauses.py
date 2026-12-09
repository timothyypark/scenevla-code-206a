"""Compare full versus active-clause language on real validation images around gate exit."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from drone_vla.flight_media import recorded_images
from drone_vla.policy_worker import PolicyWorker
from drone_vla.synthetic_recording import states
from drone_vla.trajectory import dump_json
from drone_vla.waypoint_execution import Snapshot
from drone_vla.waypoint_labels import measured_actions
from drone_vla.waypoint_policy import policy_arguments


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    policy_arguments(p)
    args = p.parse_args()
    dest = args.root / args.backend / "clauses"
    dest.mkdir(parents=True, exist_ok=False)
    trials = json.loads((args.root / "codex/validation/protocol.json").read_text())
    results = []
    with PolicyWorker.start(args, dest / "requests") as worker:
        for trial in trials:
            clauses = trial["instruction"].split("; then ")
            if len(clauses) != 2:
                continue
            physx = Path(trial["source"]) / "physx"
            state = states(physx)
            frames = list(
                map(json.loads, (physx / "frames.jsonl").read_text().splitlines())
            )
            (event,) = json.loads((physx / "validation.json").read_text())["events"]
            # Oracle diagnostic: ground-truth phase picks the language for this exposure.
            # The policy receives neither an expert waypoint nor the times of gate events.
            eligible = [
                r
                for r in frames
                if r["tick"] % 160 == 0 and r["tick"] + 720 <= state["tick"][-1]
            ]
            chosen = [
                min(eligible, key=lambda r: abs(r["t_sim"] - t))
                for t in (event["t_sim"] / 2, event["exit_t_sim"] + 2)
            ]
            assert (
                chosen[0]["t_sim"]
                < event["t_sim"]
                < event["exit_t_sim"]
                < chosen[1]["t_sim"]
            )
            labels = {
                r["tick"]: (phase, clause.strip().capitalize().rstrip(".") + ".")
                for r, phase, clause in zip(
                    chosen, ("entering", "after exit"), clauses, strict=True
                )
            }
            for frame, image in zip(
                frames, recorded_images(physx, frames), strict=True
            ):
                tick = frame["tick"]
                if tick not in labels:
                    continue
                phase, active = labels[tick]
                i = np.searchsorted(state["tick"], tick)
                assert state["tick"][i] == tick
                pose = np.r_[state["position"][i], state["orientation_wxyz"][i]]
                target = measured_actions(state, np.array([tick]), 720)[0]
                for style, text in (("full", trial["instruction"]), ("clause", active)):
                    index = len(results)
                    snapshot = Snapshot(trial["episode"], index, frame["t_sim"], pose)
                    worker.submit(
                        snapshot, cv2.cvtColor(image, cv2.COLOR_BGR2RGB), text, 0
                    )
                    deadline = time.monotonic() + args.timeout
                    while (reply := worker.poll(index)) is None:
                        assert time.monotonic() < deadline
                        time.sleep(0.01)
                    assert reply["episode"] == trial["episode"] and "rows" in reply, (
                        reply
                    )
                    step = np.array(reply["rows"][-1])
                    results.append(
                        {
                            "task": trial["task"],
                            "episode": trial["episode"],
                            "tick": tick,
                            "phase": phase,
                            "style": style,
                            "instruction": text,
                            "expert_endpoint": target.tolist(),
                            "position_error_cm": float(
                                100 * np.linalg.norm(step[:3] - target[:3])
                            ),
                            "yaw_error_deg": float(
                                np.rad2deg(
                                    abs(np.angle(np.exp(1j * (step[3] - target[3]))))
                                )
                            ),
                        }
                    )
                if tick == chosen[-1]["tick"]:
                    break
    assert len(results) == 12
    dump_json(dest / "results.json", results)


if __name__ == "__main__":
    main()
