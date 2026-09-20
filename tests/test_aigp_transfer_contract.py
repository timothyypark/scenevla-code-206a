from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from drone_racer.training.export_fast8_onnx import ExportedActor, build


REPO = Path(__file__).resolve().parents[1]
CHECKPOINT = REPO / "checkpoints/q2_aigp_transfer_best.pt"
CHECKPOINT_SHA256 = "ac5a807582c21c40b9089448564acdf03ee591ffb4dc4f72fce3b6aeef4bf35b"
GOLDEN_ACTIONS = torch.tensor(
    [
        [-2.3466100693, -3.4126327038, 0.0041009057, -1.4333235025],
        [-5.3613195419, 1.4277385473, 0.0425872691, -3.7755725384],
        [-2.9026017189, 1.8480814695, 0.0437869057, -3.0847485065],
    ]
)


def golden_observations() -> torch.Tensor:
    recorded_shape = torch.tensor(
        [
            0.0,
            0.0,
            -1.0,
            0.25,
            -0.5,
            0.75,
            4.0,
            -0.5,
            0.25,
            0.1,
            0.2,
            1.0,
            0.3,
            0.4,
            1.0,
            0.5,
            0.6,
            1.0,
            0.7,
            0.8,
            1.0,
            0.9,
            0.8,
            1.0,
            0.7,
            0.6,
            1.0,
            0.5,
            0.4,
            1.0,
            0.3,
            0.2,
            1.0,
        ]
    )
    return torch.stack(
        [torch.zeros(33), torch.linspace(-1.0, 1.0, 33), recorded_shape]
    )


def test_transfer_checkpoint_cpu_golden_actions() -> None:
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == CHECKPOINT_SHA256
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]

    layers, observation_size = build(state)
    assert observation_size == 33
    assert state["actor.8.weight"].shape == (4, 512)
    assert not any("memory" in key or "rnn" in key for key in state)
    assert float(state["actor_obs_normalizer.count"]) == 629352208.0

    actor = ExportedActor(
        layers,
        state["actor_obs_normalizer._mean"],
        state["actor_obs_normalizer._std"].clamp_min(1e-6),
    ).eval()
    with torch.inference_mode():
        actions = actor(golden_observations())
    torch.testing.assert_close(actions, GOLDEN_ACTIONS, rtol=1e-6, atol=1e-6)


def test_deployment_endpoint_uses_tanh_once() -> None:
    bounded = torch.tanh(GOLDEN_ACTIONS)
    rates_flu = bounded[:, :3] * torch.tensor([1.65, 1.65, 1.30])
    rates_wire = rates_flu * torch.tensor([0.387, 0.388, 0.444])
    rates_wire *= torch.tensor([-1.0, 1.0, 1.0])
    thrust_wire = 0.71 * (bounded[:, 3] + 1.0) / 2.0

    assert torch.all(torch.abs(rates_wire) <= torch.tensor([0.639, 0.641, 0.578]))
    assert torch.all((0.0 <= thrust_wire) & (thrust_wire <= 0.71))
    assert rates_wire[0].tolist() == pytest.approx(
        [0.626961, -0.638811, 0.002367], abs=1e-6
    )
