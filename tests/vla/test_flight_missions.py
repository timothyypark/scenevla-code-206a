"""Mission compiler, calibrated motor plant and independent acceptance together."""

import copy
from pathlib import Path

import numpy as np
import pytest

from drone_vla.flight_collection import numeric_trial
from drone_vla.flight_validation import validate_trace
from drone_vla.missions import Mission, compile_mission
from drone_vla.trajectory import Trajectory

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "configs/vla/missions/curriculum.yaml"


@pytest.fixture(scope="module")
def gate_flight() -> tuple:
    mission = Mission.read(SUITE, "gate_pass")
    tr, meta = compile_mission(mission, 57)
    trace = numeric_trial(mission, tr, meta, mission.data["trials"][0])
    return mission, tr, meta, trace


def test_actual_motor_flight_gate_order_and_camera_mount(gate_flight: tuple) -> None:
    mission, tr, meta, trace = gate_flight
    report = validate_trace(mission, meta, trace)
    assert report["passed"], report["failures"]
    assert len(report["events"]) == 1
    assert report["events"][0]["gate"] == 1
    assert np.ptp(trace["motor_forces_n"], axis=0).max() > 0.01
    # Actual bank/tilt and tracking error distinguish flight from pose playback.
    reference = tr.sample(trace["t_sim"])
    assert np.max(np.abs(trace["position"] - reference["position"])) > 1e-4
    assert (
        np.max(np.abs(trace["orientation_wxyz"] - reference["orientation_wxyz"])) > 1e-3
    )
    assert report["metrics"]["motor_fraction_max"] < 0.7
    assert report["metrics"]["body_rate_deg_s"] < 25


def test_independent_validator_rejects_rate_collision_and_wrong_order(
    gate_flight: tuple,
) -> None:
    mission, _, meta, trace = gate_flight
    for field, value, message in (
        ("angular_velocity_rig", 2.0, "body_rate_deg_s"),
        ("position", 20.0, "clearance_violation"),
        ("requested_motor_fraction", 0.99, "motor_fraction_max"),
    ):
        broken = {k: v.copy() for k, v in trace.items()}
        broken[field][len(broken[field]) // 2] = value
        report = validate_trace(mission, meta, broken)
        assert not report["passed"] and any(message in f for f in report["failures"])
    wrong = copy.deepcopy(meta)
    wrong["expected_passages"][0]["gate"] = 2
    report = validate_trace(mission, wrong, trace)
    assert not report["passed"] and any(
        "unexpected_crossing" in f for f in report["failures"]
    )


def test_semantic_expansion_and_reference_roundtrip(tmp_path: Path) -> None:
    for name in (
        "orbit_dino",
        "abort_and_realign",
        "leave_and_return",
        "visit_dog_then_dino",
        "ignore_distractor",
    ):
        mission = Mission.read(SUITE, name)
        tr, meta = compile_mission(mission, 57)
        path = tmp_path / f"{name}.npz"
        tr.save(path)
        restored = Trajectory.read(path)
        np.testing.assert_array_equal(restored.points, tr.points)
        assert tr.duration > 0 and len(meta["phases"]) >= 3
        assert (
            meta["planning_radius_m"]
            > mission.radius + mission.data["limits"]["clearance_m"]
        )
        if name == "abort_and_realign":
            kinds = [p["kind"] for p in meta["phases"]]
            assert (
                kinds.index("misaligned_approach")
                < kinds.index("abort_back_away")
                < kinds.index("gate_cross")
            )
            assert len(meta["expected_passages"]) == 1
        if name == "orbit_dino":
            orbit = next(p for p in meta["phases"] if p["kind"] == "orbit")
            assert np.isclose(orbit["orbit_arc_rad"], 2 * np.pi)


def test_search_requires_out_of_view_then_acquisition() -> None:
    mission = Mission.read(SUITE, "find_dog")
    tr, meta = compile_mission(mission, 4)
    trace = numeric_trial(mission, tr, meta, mission.data["trials"][0])
    report = validate_trace(mission, meta, trace)
    assert report["passed"], report["failures"]
    away = next(p for p in report["phases"] if p["kind"] == "search_away")
    assert away["attention_fraction"] == 1
    # Camera looking away throughout cannot pass merely by reaching the position.
    trace["T_world_camera_optical"][:, :3, :3] = trace["T_world_camera_optical"][
        0, :3, :3
    ]
    rejected = validate_trace(mission, meta, trace)
    assert not rejected["passed"] and any(
        "attention visible failed" in f for f in rejected["failures"]
    )


def test_unknown_object_front_is_never_certified() -> None:
    mission = Mission.read(SUITE, "approach_behind")
    tr, meta = compile_mission(mission, 6)
    trace = numeric_trial(mission, tr, meta, mission.data["trials"][0])
    report = validate_trace(mission, meta, trace)
    assert not report["passed"]
    assert any("front direction unconfirmed" in f for f in report["failures"])


def test_recorded_curriculum_and_corrupt_mask_rejection(tmp_path: Path) -> None:
    """Opt-in independent audit of actual PhysX RGB, stress traces and rendered masks."""
    import json
    import os

    from PIL import Image

    from drone_vla.flight_audit import inspect_batch, inspect_visibility

    if "VLA_FLIGHT_EVIDENCE" not in os.environ:
        pytest.skip("Set VLA_FLIGHT_EVIDENCE and VLA_LABEL_VOLUME to a collected batch")
    batch = Path(os.environ["VLA_FLIGHT_EVIDENCE"])
    volume = Path(os.environ["VLA_LABEL_VOLUME"])
    report = inspect_batch(batch, volume)
    assert report["qualified"] == report["requested"] > 0
    assert all(e["cpu_trials"] >= 3 for e in report["episodes"])
    manifest = json.loads((batch / "batch_manifest.json").read_text())
    entry = manifest["episodes"][0]
    original = batch / entry["folder"]
    clone = tmp_path / "corrupt"
    clone.mkdir()
    (clone / "physx").symlink_to(
        (original / "physx").resolve(), target_is_directory=True
    )
    (clone / "mission.json").symlink_to((original / "mission.json").resolve())
    (clone / "visibility").mkdir()
    for source in (original / "visibility").iterdir():
        (clone / "visibility" / source.name).symlink_to(source.resolve())
    path = clone / "visibility/00000000.png"
    pixels = np.asarray(Image.open(path)).copy()
    pixels[0, 0] = (int(pixels[0, 0]) + 1) % 5
    path.unlink()
    Image.fromarray(pixels).save(path)
    mission = Mission.read(Path(manifest["suite"]), entry["mission"])
    with pytest.raises(AssertionError):
        inspect_visibility(clone, mission, volume)


def test_generation_retains_unique_references_and_all_stress_evidence(
    tmp_path: Path,
) -> None:
    import json

    from drone_vla.flight_collection import generate
    from drone_vla.synthetic_recording import digest

    output = tmp_path / "batch"
    result = generate(SUITE, output, 2, 913, ["approach_dog"], 1)
    assert not result["failures"] and len(result["episodes"]) == 2
    assert len({entry["reference_signature"] for entry in result["episodes"]}) == 2
    for entry in result["episodes"]:
        folder = output / entry["folder"]
        trials = json.loads((folder / "cpu_validation.json").read_text())
        assert len(trials) == 3 and all(t["passed"] for t in trials)
        for trial in trials:
            assert digest(folder / trial["trace"]) == trial["trace_sha256"]
            with np.load(folder / trial["trace"], allow_pickle=False) as trace:
                assert len(trace["t_sim"]) > 1000
                assert np.ptp(trace["motor_forces_n"], axis=0).max() > 0
        assert (folder / "attempt_000/reference.npz").exists()
    assert not result["training_ready"] and (output / "preview.html").exists()


def test_mpcc_path_control_and_geometric_stop_use_the_motor_plant() -> None:
    """Exercise the actual pinned upstream controller, adapter, plant and validator."""
    import sys
    from typing import Any

    from drone_vla.flight_collection import CollectionPlant, controller_imports, rollout
    from drone_vla.mpcc_probe import MPCC_ROOT, HybridProbe

    if not (MPCC_ROOT / "mpcc_sim/aim.py").exists():
        pytest.skip("Run scripts/setup_vla_mpcc.sh for the private team controller")
    controller_imports()
    sys.path.insert(0, str(MPCC_ROOT))
    mission = Mission.read(
        ROOT / "configs/vla/missions/curriculum_faces.yaml", "approach_dog"
    )
    tr, meta = compile_mission(mission, 57)
    trial = mission.data["trials"][0]
    plant = CollectionPlant(
        Path(mission.data["hardware"]),
        tr.points[0].copy(),
        float(tr.angles[0, 0]),
        1 / 480,
    )
    policies: list[HybridProbe] = []
    tuning = {
        "speed": 0.15,
        "lag": 0.10,
        "lookahead": 0.02,
        "acceleration": 0.5,
        "control_hz": 60,
    }

    def factory(config: Any) -> HybridProbe:
        policy = HybridProbe(config, mission, tr, meta, tuning)
        policies.append(policy)
        return policy

    trace = rollout(
        mission,
        tr,
        meta,
        trial,
        plant,
        controller_factory=factory,
        command_slew_deg_s2=60,
    )
    records = policies[0].records
    assert 0 < sum(r["mpcc_active"] for r in records) < len(records)
    assert policies[0].controllers[0].get_diagnostics()["theta"] > 0.05
    trace["reference_position"] = np.array([r["projection"] for r in records])
    report = validate_trace(mission, meta, trace)
    assert report["passed"], report["failures"]
    assert np.ptp(trace["motor_forces_n"], axis=0).max() > 0.01


def test_policy_orbit_score_requires_motion_after_acquiring_the_view() -> None:
    from docs.vla.evidence.controller_robustness.score import ordered_phases

    mission = Mission.read(SUITE, "orbit_dino")
    tr, meta = compile_mission(mission, 57)
    times = np.arange(0, tr.duration, 0.1)
    trace = tr.sample(times)
    camera = trace["T_world_camera_optical"]
    speed = np.linalg.norm(trace["velocity_world"], axis=1)
    steps, failures = ordered_phases(meta, mission, times, camera, speed, [])
    assert not failures and len(steps) == 2
    orbit = next(p for p in meta["phases"] if p["kind"] == "orbit")
    midpoint = np.searchsorted(times, (orbit["start_s"] + orbit["end_s"]) / 2)
    # An aircraft that flies half a circle and hovers still has the right
    # radius and a centered target. Only the angular-progress check fails.
    camera[midpoint:] = camera[midpoint]
    speed[midpoint:] = 0
    steps, failures = ordered_phases(meta, mission, times, camera, speed, [])
    assert len(steps) == 1 and failures == [f"missing {orbit['id']} (orbit)"]


def test_continuous_transit_records_motion_while_observing_gate(tmp_path: Path) -> None:
    mission = Mission.read(
        ROOT / "configs/vla/missions/collection_1000.yaml", "gate_pass"
    )
    mission.data["continuous_transit"] = True
    mission.data["reference"] = {
        **mission.data["reference"],
        "speed_m_s": 0.38,
        "yaw_rate_deg_s": 36,
        "yaw_acceleration_deg_s2": 45,
    }
    mission.data["limits"] = {
        **mission.data["limits"],
        "gate_speed_m_s": 0.5,
        "body_rate_deg_s": 65,
    }
    reference, meta = compile_mission(mission, 57)
    file = tmp_path / "reference.npz"
    reference.save(file)
    restored = Trajectory.read(file)
    trace = numeric_trial(mission, restored, meta, mission.data["trials"][0])
    report = validate_trace(mission, meta, trace)
    assert report["passed"], report["failures"]
    observe = next(
        i for i, ph in enumerate(meta["phases"]) if ph["kind"] == "gate_observe"
    )
    positions = trace["position"][trace["step_index"] == observe]
    assert np.linalg.norm(positions[-1] - positions[0]) > 0.25
    speed = np.linalg.norm(
        trace["velocity_world"][trace["step_index"] == observe], axis=1
    )
    assert np.median(speed) > 0.05
