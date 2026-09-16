from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.campaign_plant_morph import (
    AIGP_WIRE_SIGNS,
    INCUMBENT_SAFETY,
    LOWER_SHOCK_SAFETY,
    NATIVE_RATE_GAIN_RANGES,
    NATIVE_T2W_RANGE,
    STAGES,
    exclusive_lock,
    latency_at,
    overrides,
    plant_at,
    safety_chunks,
    stage_is_accepted,
    stage_label,
    stage_metrics,
    verify_checkpoint_contract,
    verify_release,
)


def test_lower_shock_stage_is_present_and_stricter() -> None:
    assert [stage.alpha for stage in STAGES[:2]] == [0.0, 0.125]
    assert STAGES[1].iterations == 64
    assert STAGES[1].safety_interval == 16
    assert stage_label(0.125) == "alpha_0.125"
    assert STAGES[1].safety_gate == LOWER_SHOCK_SAFETY
    assert STAGES[1].safety_gate.max_collision < INCUMBENT_SAFETY.max_collision
    assert STAGES[1].safety_gate.max_floor < INCUMBENT_SAFETY.max_floor
    assert (
        STAGES[1].safety_gate.max_action_violation
        < INCUMBENT_SAFETY.max_action_violation
    )


def test_stage_metrics_and_rollback_gate() -> None:
    incumbent_summary = {
        "frac_complete": INCUMBENT_SAFETY.min_completion,
        "action_violation_fraction": INCUMBENT_SAFETY.max_action_violation,
        "termination_fraction": {
            "collision": INCUMBENT_SAFETY.max_collision,
            "floor": INCUMBENT_SAFETY.max_floor,
        },
    }
    metrics = stage_metrics(incumbent_summary)
    assert metrics["completion"] == pytest.approx(INCUMBENT_SAFETY.min_completion)
    assert metrics["collision"] == pytest.approx(INCUMBENT_SAFETY.max_collision)
    assert metrics["floor"] == pytest.approx(INCUMBENT_SAFETY.max_floor)
    assert metrics["action_violation"] == pytest.approx(
        INCUMBENT_SAFETY.max_action_violation
    )
    assert stage_is_accepted(incumbent_summary, INCUMBENT_SAFETY)

    regressed_summary = {
        "frac_complete": 0.734375,
        "action_violation_fraction": 0.18311429653421601,
        "termination_fraction": {
            "collision": 0.140625,
            "floor": 0.0625,
        },
    }
    assert not stage_is_accepted(regressed_summary, LOWER_SHOCK_SAFETY)


def test_exclusive_lock_rejects_duplicate_and_cleans_up(tmp_path: Path) -> None:
    lock = tmp_path / "eval.lock"
    with exclusive_lock(lock, owner="first-owner"):
        assert lock.is_file()
        with pytest.raises(RuntimeError, match="lock already held"):
            with exclusive_lock(lock, owner="second-owner"):
                pass
    assert not lock.exists()


def test_release_marker_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from scripts import campaign_plant_morph as campaign

    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    marker = tmp_path / "release.json"
    marker.write_text(
        '{"schema":"q2_ppo_campaign_release_v1","released":false,'
        '"checkpoint_sha256":"blocked","num_envs":2048,"eval_attempts":64,'
        '"start_alpha":0.125,"auth60_active":true,"gpu1_owner_active":true,'
        '"obsolete_pid_2189153_absent":false}\n'
    )
    monkeypatch.setattr(campaign, "RELEASE_MARKER", marker)
    with pytest.raises(AssertionError):
        verify_release(checkpoint, 2048, 64, 0.125)

    marker.write_text(
        json.dumps(
            {
                "schema": "q2_ppo_campaign_release_v1",
                "released": True,
                "checkpoint_sha256": hashlib.sha256(b"checkpoint").hexdigest(),
                "num_envs": 2048,
                "eval_attempts": 64,
                "start_alpha": 0.125,
                "auth60_active": False,
                "gpu1_owner_active": False,
                "obsolete_pid_2189153_absent": True,
            }
        )
    )
    monkeypatch.setattr(campaign, "OBSOLETE_PID", 999_999_999)
    verify_release(checkpoint, 2048, 64, 0.125)


def test_transfer_checkpoint_contract_is_feed_forward() -> None:
    verify_checkpoint_contract(
        Path("checkpoints/q2_aigp_transfer_best.pt").resolve()
    )


def test_alpha_0125_native_interpolation_has_nonzero_latency() -> None:
    plant = plant_at(0.125)
    assert latency_at(0.0) == (0, 0, 0, 0)
    assert plant.max_rates == pytest.approx((2.83125, 2.83125, 2.7875))
    assert plant.rate_poles == (122.0, 119.6, 42.9)
    assert plant.accel_caps == pytest.approx(
        (167.13750000000002, 115.89999999999999, 88.35000000000001)
    )
    assert plant.thrust_curve == pytest.approx((6.974125, 1.48125, -0.024))
    assert plant.thrust_cap == pytest.approx(7.625)
    assert plant.latency == (1, 1, 1, 1)
    assert latency_at(1.0) == (3, 3, 2, 3)
    assert AIGP_WIRE_SIGNS == (-1.0, 1.0, 1.0)

    values = overrides(0.125, train=True)
    expected_rate = [
        [1.0 + 0.125 * (low - 1.0), 1.0 + 0.125 * (high - 1.0)]
        for low, high in NATIVE_RATE_GAIN_RANGES
    ]
    assert f"env.actions.control_action.dr_rate_gain_scale={expected_rate}" in values
    assert all(low < 1.0 < high for low, high in expected_rate)
    t2w = [
        1.0 + 0.125 * (NATIVE_T2W_RANGE[0] - 1.0),
        1.0 + 0.125 * (NATIVE_T2W_RANGE[1] - 1.0),
    ]
    assert f"env.actions.control_action.dr_t2w_scale={t2w}" in values


def test_stage_loop_rolls_back_after_rejected_safety_chunk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from scripts import campaign_plant_morph as campaign

    accepted_summary = {
        "frac_complete": LOWER_SHOCK_SAFETY.min_completion,
        "action_violation_fraction": LOWER_SHOCK_SAFETY.max_action_violation,
        "termination_fraction": {
            "collision": LOWER_SHOCK_SAFETY.max_collision,
            "floor": LOWER_SHOCK_SAFETY.max_floor,
        },
    }
    rejected_summary = {
        "frac_complete": 0.734375,
        "action_violation_fraction": 0.18311429653421601,
        "termination_fraction": {
            "collision": 0.140625,
            "floor": 0.0625,
        },
    }

    checkpoint = tmp_path / "incumbent.pt"
    checkpoint.write_text("checkpoint")
    campaign.OUTPUT = tmp_path / "outputs"
    campaign.EXPERIMENT = tmp_path / "logs"
    campaign.OUTPUT.mkdir(parents=True, exist_ok=True)
    campaign.EXPERIMENT.mkdir(parents=True, exist_ok=True)

    calls: list[tuple[str, object]] = []

    def fake_evaluate(
        candidate_checkpoint: Path, stage: object, attempts: int, phase: str
    ) -> dict[str, float]:
        calls.append((phase, candidate_checkpoint.name, attempts))
        return accepted_summary if phase == "baseline" else rejected_summary

    def fake_train(
        candidate_checkpoint: Path,
        stage: object,
        num_envs: int,
        iterations: int,
        boundary: int,
    ) -> Path:
        calls.append(("train", iterations, boundary))
        candidate = tmp_path / f"model_{boundary}.pt"
        candidate.write_text(f"candidate-{boundary}")
        return candidate

    class DummyLock:
        def __enter__(self) -> None:
            return None

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

    monkeypatch.setattr(campaign, "verify_assumptions", lambda: None)
    monkeypatch.setattr(campaign, "verify_checkpoint_contract", lambda *args: None)
    monkeypatch.setattr(campaign, "verify_release", lambda *args: None)
    monkeypatch.setattr(campaign, "evaluate", fake_evaluate)
    monkeypatch.setattr(campaign, "train", fake_train)
    monkeypatch.setattr(campaign, "exclusive_lock", lambda *args, **kwargs: DummyLock())
    monkeypatch.setattr(
        campaign.argparse.ArgumentParser,
        "parse_args",
        lambda self: SimpleNamespace(
            checkpoint=checkpoint,
            num_envs=8,
            eval_attempts=64,
            start_alpha=0.125,
            preflight_only=False,
        ),
    )

    assert campaign.main() == 0
    assert calls == [
        ("baseline", "incumbent.pt", 64),
        ("train", 16, 16),
        ("candidate_0016", "model_16.pt", 64),
    ]
    result = json.loads((campaign.OUTPUT / "campaign_result.json").read_text())
    assert not result["all_stages_accepted"]
    assert not result["zero_shot_export_eligible"]
    assert result["rejection"]["boundary"] == 16
    assert result["final_accepted_checkpoint_sha256"] == hashlib.sha256(
        b"checkpoint"
    ).hexdigest()


def test_every_training_stage_has_bounded_safety_checkpoints() -> None:
    assert safety_chunks(STAGES[0]) == []
    assert safety_chunks(STAGES[1]) == [(16, 16), (16, 32), (16, 48), (16, 64)]
    for stage in STAGES[1:]:
        chunks = safety_chunks(stage)
        boundaries = [boundary for _chunk, boundary in chunks]
        assert boundaries[-1] == stage.iterations
        assert max(chunk for chunk, _boundary in chunks) <= 25
