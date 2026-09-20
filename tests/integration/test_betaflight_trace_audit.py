"""Replay real firmware rollout traces through observation/action and reward checks."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/validation"))
from audit_betaflight_learning import audit_episode


@pytest.mark.parametrize(
    "relative",
    [
        "betaflight_training_01/rollout_000",
        "betaflight_training_dr_01/rollout_000",
        "betaflight_terminal_capture_01",
    ],
)
def test_actual_firmware_trace_replays_and_rescores(relative: str) -> None:
    directory = Path(__file__).parents[2] / "logs/validation_20260920_090830" / relative
    if not (directory / "report.json").exists():
        pytest.skip("requires the recorded actual Betaflight rollout")
    report = json.loads((directory / "report.json").read_text())
    actor = next(
        value for path, value in report["hashes"].items() if path.endswith(".pt")
    )
    torch.set_num_threads(1)
    audit = audit_episode(directory, actor)
    assert audit["transitions"] > 50 and audit["rc_replay_exact"]
    if relative == "betaflight_terminal_capture_01":
        assert audit["terminal_reward_error"] == 0
