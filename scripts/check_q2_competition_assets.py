#!/usr/bin/env python3
"""Validate the checked-in Q2 competition calibration and reset rail."""

from __future__ import annotations

import json
import math
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
TRACKS = REPO / "drone_racer/tracks"
RAIL = TRACKS / "q2_competition_reset_rail.json"
CALIBRATION = TRACKS / "q2_competition_calibration.json"


def main() -> None:
    rail = json.loads(RAIL.read_text())
    calibration = json.loads(CALIBRATION.read_text())
    assert rail["schema"] == "q2_competition_reset_rail/1"
    assert calibration["schema"] == "q2_competition_distribution_calibration/1"

    records = len(rail["tau"])
    fields = (
        "p_enu",
        "v_enu",
        "quat_wxyz",
        "omega_flu",
        "next_gate",
        "action_history_squashed",
        "collective_tw_state",
        "passage_gate",
        "time_from_passage_s",
    )
    assert records == calibration["train_rail_records"] == 16_387
    assert all(len(rail[field]) == records for field in fields)
    assert rail["meta"]["history_steps"] == 16
    assert all(
        len(history) == 16 and all(len(action) == 4 for action in history)
        for history in rail["action_history_squashed"]
    )
    assert all(
        math.isfinite(value)
        for field in ("p_enu", "v_enu", "quat_wxyz", "omega_flu")
        for row in rail[field]
        for value in row
    )
    assert all(
        math.isfinite(value)
        for history in rail["action_history_squashed"]
        for action in history
        for value in action
    )

    model = calibration["perception_model"]
    assert len(model["edge_bin_upper_px"]) == 4
    assert len(model["association_probability"]) == 5
    assert all(len(row) == 5 for row in model["association_probability"])
    assert all(
        0.0 <= probability <= 1.0
        for row in model["association_probability"]
        for probability in row
    )
    train = set(calibration["train_logs"])
    holdout = set(calibration["holdout_logs"])
    assert train.isdisjoint(holdout)

    counts = {
        gate: rail["passage_gate"].count(gate)
        for gate in sorted(set(rail["passage_gate"]))
    }
    print(
        f"Q2 competition assets OK: {records} reset states, "
        f"passage-window rows {counts}, disjoint holdout {sorted(holdout)}"
    )


if __name__ == "__main__":
    main()
