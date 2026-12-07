"""Compare the native checkpoints on identical starts and bundle the candidate for transfer."""

import argparse
from collections.abc import Iterator
from pathlib import Path
from statistics import median

import numpy as np

from docs.vla.evidence.expert_transit.package import tree, write_zip
from drone_vla.episode_catalog import read_json
from drone_vla.trajectory import dump_json


def report(campaign: Path, model: Path) -> None:
    directory = campaign / "checkpoint-comparison"
    original, candidate = (
        read_json(directory / k / "protocol.json") for k in ("original", "candidate")
    )
    assert original == candidate and len(original) == 8
    results = {}
    for key in ("original", "candidate"):
        scores = read_json(directory / key / "scores.json")
        assert [r["episode"] for r in scores] == [r["episode"] for r in original]
        flights = []
        for row in scores:
            assert row["controller"]["success"] and not row["stationary"]["success"]
            outcome = row["openvla"]
            trace = read_json(directory / key / row["episode"] / "trace.json")
            pos = np.array([r["p"] for r in trace])
            distance = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
            duration = trace[-1]["t"] - trace[0]["t"]
            assert duration > 0
            flights.append(
                {
                    "episode": row["episode"],
                    "task": row["task"],
                    "mission_success": outcome["success"],
                    "completed_passages": len(outcome["passages"]),
                    "collision": outcome["collision"],
                    "mean_path_speed_m_s": distance / duration,
                    "simulation_s": outcome["simulation_s"],
                    "plans_accepted": outcome["accepted"],
                    "plans_requested": outcome["requests"],
                    "plan_statuses": outcome["plan_statuses"],
                    "failures": outcome["failures"],
                }
            )
        results[key] = {
            "successes": sum(r["mission_success"] for r in flights),
            "flights_with_completed_passage": sum(
                r["completed_passages"] > 0 for r in flights
            ),
            "collisions": sum(r["collision"] for r in flights),
            "median_episode_mean_path_speed_m_s": median(
                r["mean_path_speed_m_s"] for r in flights
            ),
            "flights": flights,
        }
    out = directory / "comparison.json"
    dump_json(
        out, {"split": "val", "matched_starts": len(original), "checkpoints": results}
    )
    # Keep policy diagnostics beside the demonstration evidence in the full release.
    audit = campaign / "evaluation/wave2-recorded"
    audit.mkdir(parents=True, exist_ok=True)
    (audit / "checkpoint-comparison.json").write_bytes(out.read_bytes())

    def entries() -> Iterator[tuple[Path, Path]]:
        yield from tree(model, Path(model.name))
        yield out, Path(model.name) / "validation/comparison.json"
        for key in results:
            yield (
                directory / key / "scores.json",
                Path(model.name) / "validation" / f"{key}-scores.json",
            )

    write_zip(model.with_suffix(".zip"), entries())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    report(args.campaign, args.model)
