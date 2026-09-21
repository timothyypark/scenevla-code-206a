"""Actual reference/controller/RC/plant flights, scored without estimated progress."""

from pathlib import Path

import numpy as np
import pytest
from flightstack_sim.flight import SCENARIOS, configuration, run
from flightstack_sim.scoring import Course, score

ROOT = Path(__file__).resolve().parents[3] / "AIGP_main_flightstack_ck_dev"
HARDWARE = ROOT / "calibrations/aigp_drone691460/dynamics/archer_b2_hw.yaml"
TRACK = ROOT / "config/perception/gate_map.yaml"


@pytest.mark.parametrize("scenario", ["nominal", "state_noise", "combined"])
def test_two_laps_with_independent_truth_scoring(scenario: str) -> None:
    result, traces = run(ROOT, HARDWARE, TRACK, SCENARIOS[scenario], seed=3)
    assert result["passed"], result
    assert result["targets_passed"] == 23
    assert result["minimum_body_clearance_m"] > 0.15
    assert result["estimated_targets"] == result["targets_passed"]
    assert np.all(np.isfinite(traces["position"]))
    # Ground truth, not estimated success, determines whether a flight passes.
    shifted = traces["position"] + [0, 0, 0.65]
    bad = score(Course.read(TRACK), traces["t"], shifted)
    assert not bad["passed"]
    assert bad["collisions"]
    reverse = score(Course.read(TRACK), traces["t"], traces["position"][::-1])
    assert not reverse["passed"]


def test_hardware_profile_is_used_without_changing_deployment_defaults() -> None:
    controller, mapper, plant, _ = configuration(ROOT, HARDWARE)
    assert controller.mass == plant.mass == 1.625
    assert controller.thrust_max == 30.0
    assert mapper.max_thrust == plant.max_thrust == pytest.approx(1.625 * 9.81 * 3.6)
    assert plant.drag == 0.30
    assert mapper.throttle_override
