"""Actual firmware trace -> PPO update -> independently loaded exported policy."""

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/validation"))
from train_betaflight_policy import rollout_data, update_policy


def test_actual_rollout_changes_policy_and_export_replays(tmp_path: Path) -> None:
    path = os.environ.get("AIGP_BETAFLIGHT_LEARNING_TRACE")
    if not path:
        pytest.skip("requires a completed actual Betaflight stochastic rollout")
    output = Path(path)
    report = json.loads((output / "report.json").read_text())
    actor_path = next(
        Path(p) for p in report["hashes"] if p.endswith("actor_normalized.pt")
    )
    assert report["transport_completed"] and report["required_targets"] == 24
    assert "costa_mesa_2lap_splits" in report["track"]
    torch.set_num_threads(1)
    torch.manual_seed(20260970)
    actor = torch.jit.load(str(actor_path), map_location="cpu").eval()
    normalizer = copy.deepcopy(dict(actor.named_children())["0"])
    critic = nn.Sequential(
        normalizer, nn.Linear(39, 128), nn.ELU(), nn.Linear(128, 1)
    ).eval()
    std = torch.tensor(report["action_noise_std"])
    data = rollout_data(output, actor, critic, std)
    assert len(data["obs"]) == report["reward_count"]
    before = actor(data["obs"]).detach().clone()
    with np.load(output / "trace.npz") as trace:
        commands = trace["policy_samples"][:, 44:]
        assert np.equal(commands, np.round(commands)).all()
        assert (commands[:, 4] == 1800).all()
        bootstrap = (
            critic(torch.tensor(trace["terminal_observation"])[None])
            .flatten()[0]
            .detach()
            if report["policy_termination"] == "time_out"
            else torch.tensor(0.0)
        )
        torch.testing.assert_close(
            data["returns"][-1], data["rewards"][-1] + 0.9975 * bootstrap
        )
    result = update_policy(
        actor,
        critic,
        torch.optim.Adam(actor.parameters(), lr=3e-5),
        torch.optim.Adam(critic.parameters(), lr=3e-4),
        data,
        std,
    )
    assert result["actor_parameter_change_l2"] > 0
    after = actor(data["obs"]).detach()
    assert (before - after).abs().max() > 1e-5
    exported = tmp_path / "learned.pt"
    torch.jit.save(actor, str(exported))
    reloaded = torch.jit.load(str(exported)).eval()
    torch.testing.assert_close(reloaded(data["obs"]), after)
    assert torch.isfinite(after).all()
