"""Independently rescore recorded Betaflight learning transitions and replay actors.

Audits published update batches only. The first collector omitted terminal
root state, so its last reward cannot be independently reconstructed exactly.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from drone_racer.interfaces.physical_policy_adapter import PhysicalPolicyAdapter
from maps.course import TRACK, PhysicalCourse


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rescore_rohan(
    previous: np.ndarray,
    state: np.ndarray,
    target: np.ndarray,
    rotation: np.ndarray,
    passed: bool,
    reason: str,
    raw: np.ndarray,
    contract: dict,
) -> float:
    """Independent NumPy reconstruction from the saved objective and root state."""
    assert contract["name"] == "rohan_costa_mesa_v1"
    cfg = contract["coefficients"]
    before, after = (previous - target) @ rotation, (state[:3] - target) @ rotation
    missed = before[0] < 0 <= after[0] and not passed
    failed = reason in {"contact", "floor", "tilt", "flyaway", "stalled"}
    progress = np.linalg.norm(before) - np.linalg.norm(after)
    if failed:
        progress = min(0.0, progress)
    distance = np.linalg.norm(target - state[:3])
    w, x, y, z = state[3:7]
    forward = np.array(
        [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]
    )
    cosine = np.dot(forward, target - state[:3]) / max(distance, 1e-9)
    heading = np.exp(-np.arccos(np.clip(cosine, -1, 1)) / cfg["heading_decay_rad"])
    pushing = (
        -cfg["push_distance_m"] < after[0] < 0
        and np.max(np.abs(after[1:])) < cfg["push_distance_m"]
        and np.dot(state[7:10], rotation[:, 0]) > cfg["push_min_speed_m_s"]
    )
    return float(
        cfg["progress_per_m"] * progress
        + cfg["gate_event"] * (int(passed and not failed) - int(missed))
        + cfg["failure_event"] * failed
        + 0.02
        * (
            cfg["angular_rate_per_s"] * np.square(state[10:13]).sum()
            + cfg["heading_per_s"] * heading * (distance > 1e-9) * (not failed)
            + cfg["push_per_s"] * pushing * (not failed)
            + cfg["alive_per_s"] * (not failed and reason != "complete")
            + cfg["action_bounds_per_s"]
            * np.square(np.maximum(np.abs(raw) - 1, 0)).sum()
        )
    )


def audit_episode(directory: Path, expected_actor: str) -> dict:
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text())
    assert report["transport_completed"] and not report["changed_inputs"]
    actor_path = next(Path(p) for p in report["hashes"] if p.endswith(".pt"))
    assert digest(actor_path) == expected_actor == report["hashes"][str(actor_path)]
    with np.load(directory / "trace.npz") as trace:
        arrays = {name: trace[name] for name in trace.files}
    assert all(np.isfinite(array).all() for array in arrays.values())
    controls, samples, rewards = (
        arrays["policy_samples"],
        arrays["state_samples"],
        arrays["rewards"],
    )
    assert len(controls) == len(rewards) == report["reward_count"]
    if "reward_contract" in report:
        np.testing.assert_allclose(arrays["reward_terms"].sum(-1), rewards, atol=1e-10)
    assert len(samples) == len(controls) * 10
    np.testing.assert_allclose(
        controls[:, 0], np.arange(len(controls)) * 0.02, atol=1e-10
    )
    np.testing.assert_allclose(
        samples[:, 0], np.arange(len(samples)) * 0.002, atol=1e-10
    )
    np.testing.assert_allclose(np.linalg.norm(samples[:, 4:8], axis=1), 1, atol=1e-10)
    assert (arrays["status"][:, 2] == 1).all()
    adapter = PhysicalPolicyAdapter(
        actor_path,
        report["timing_role"],
        report["seed"],
        tuple(report["action_noise_std"]),
    )
    assert adapter.timing_source == report["timing_source"]
    hover = np.array([0, 0, 0, 2 * (report["hover_rc"] - 1100) / 300 - 1])
    adapter.reset(np.array(report["initial_state"]), hover)
    track = Path(report["track"])
    # Archived reports retain their original paths after repository reorganization.
    if not track.exists():
        track = TRACK.parent / track.name
    course = PhysicalCourse(track)
    if "gate_randomization" in report:
        bounds = report["gate_randomization"]
        course.randomize(
            report["seed"],
            bounds["position_m"],
            np.deg2rad(bounds["yaw_deg"]),
            bounds["scale_fraction"],
        )
        np.testing.assert_allclose(course.centers, report["gate_centers"], atol=1e-12)
        np.testing.assert_allclose(course.yaws, report["gate_yaws"], atol=1e-12)
    course.index = 0 if report["start"] == "handoff" else report["gate"]
    positions = samples[::10, 1:4]
    reward_errors, observation_error, action_error = [], 0.0, 0.0
    passed = 0
    for index, sample in enumerate(samples):
        state = sample[1:14]
        if index % 10 == 0:
            step = index // 10
            if step:
                target, rotation = (
                    course.centers[course.index],
                    course.rotations[course.index],
                )
                a, b = (
                    (positions[step - 1] - target) @ rotation,
                    (positions[step] - target) @ rotation,
                )
                crossing = False
                if a[0] < 0 <= b[0]:
                    intersection = a + (-a[0] / (b[0] - a[0])) * (b - a)
                    crossing = bool(np.max(np.abs(intersection[1:])) < 0.75)
                progress = np.linalg.norm(a) - np.linalg.norm(b)
                raw = torch.tensor(controls[step - 1, 40:44], dtype=torch.float32)
                bound_cost = 0.002 * float((raw.abs() - 1).clamp_min(0).square().sum())
                expected_reward = 2 * progress + 10 * crossing - 0.001 - bound_cost
                if "reward_contract" in report:
                    expected_reward = rescore_rohan(
                        positions[step - 1],
                        state,
                        target,
                        rotation,
                        crossing,
                        "",
                        controls[step - 1, 40:44],
                        report["reward_contract"],
                    )
                reward_errors.append(abs(rewards[step - 1] - expected_reward))
                if crossing:
                    passed += 1
                    course.index = min(course.index + 1, course.required - 1)
            rc = adapter.control(state, course.corners(state[:3]), step)
            observation_error = max(
                observation_error,
                float(
                    np.max(
                        np.abs(adapter.observation.numpy()[0] - controls[step, 1:40])
                    )
                ),
            )
            action_error = max(
                action_error,
                float(
                    np.max(
                        np.abs(adapter.raw_action.numpy()[0] - controls[step, 40:44])
                    )
                ),
            )
            np.testing.assert_array_equal(rc, controls[step, 44:52])
        adapter.record(state)
    max_reward_error = max(reward_errors, default=0.0)
    terminal_error = None
    if "terminal_state" in arrays:
        state = arrays["terminal_state"]
        target, rotation = course.centers[course.index], course.rotations[course.index]
        a = (positions[-1] - target) @ rotation
        b = (state[:3] - target) @ rotation
        crossing = False
        reason = report["policy_termination"]
        if reason not in {"contact", "floor", "tilt", "time_out"} and a[0] < 0 <= b[0]:
            intersection = a + (-a[0] / (b[0] - a[0])) * (b - a)
            crossing = bool(np.max(np.abs(intersection[1:])) < 0.75)
        cost = (
            20
            if reason in {"contact", "floor", "tilt", "flyaway"}
            else 5
            if reason == "stalled"
            else 0
        )
        raw = torch.tensor(controls[-1, 40:44], dtype=torch.float32)
        bound_cost = 0.002 * float((raw.abs() - 1).clamp_min(0).square().sum())
        expected = (
            2 * (np.linalg.norm(a) - np.linalg.norm(b))
            + 10 * crossing
            - 0.001
            - cost
            - bound_cost
        )
        if "reward_contract" in report:
            expected = rescore_rohan(
                positions[-1],
                state,
                target,
                rotation,
                crossing,
                reason,
                controls[-1, 40:44],
                report["reward_contract"],
            )
        terminal_error = abs(float(rewards[-1]) - expected)
        assert terminal_error < 1e-7
        passed += int(crossing)
        course.index = min(course.index + int(crossing), course.required - 1)
        terminal = adapter.observe(state, course.corners(state[:3]), len(controls))
        np.testing.assert_allclose(
            terminal.numpy()[0], arrays["terminal_observation"], atol=2e-5
        )
    assert max_reward_error < 1e-7
    assert observation_error < 2e-5 and action_error < 5e-5
    if report["policy_termination"] != "complete" or terminal_error is not None:
        assert passed == report["gates"]
    return {
        "rollout": directory.name,
        "actor_sha256": expected_actor,
        "report_sha256": digest(report_path),
        "trace_sha256": digest(directory / "trace.npz"),
        "transitions": len(controls),
        "rewards_independently_rescored": len(reward_errors),
        "terminal_reward": float(rewards[-1]),
        "terminal_reward_error": terminal_error,
        "maximum_reward_error": max_reward_error,
        "maximum_observation_replay_error": observation_error,
        "maximum_sampled_action_replay_error": action_error,
        "rc_replay_exact": True,
        "ordered_crossings_before_terminal": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    torch.set_num_threads(1)
    result = {
        "scope": "All published accepted episodes when each run's progress is read. Independent reward/crossing rescore, full recorded observation/noise/RC replay, finite arrays and ZIP CRC on load. Terminal reward error is null when the collector omitted terminal root state; such final rewards cannot be independently rescored.",
        "runs": {},
    }
    for run in args.runs:
        progress = json.loads((run / "progress.json").read_text())
        rows = []
        for update in progress:
            for episode in update["episodes"]:
                if episode["exit_code"] == 0 and episode["transport_completed"]:
                    rows.append(
                        audit_episode(
                            run / f"rollout_{episode['rollout']:03d}",
                            episode["actor_sha256"],
                        )
                    )
                    print(json.dumps({"run": run.name, **rows[-1]}), flush=True)
        result["runs"][run.name] = {
            "updates_in_audit": len(progress),
            "episodes": rows,
            "manifest_sha256": digest(run / "manifest.json"),
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
