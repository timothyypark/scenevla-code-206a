"""Generate and validate motor-driven mission rollouts in simulation time.

The explicit baseline is the pinned geometric controller plus a simulated rate
servo. It is not Betaflight timing validation. The separate MPCC probe evaluates
the newer perception-aware controller before admitting it to collection.
"""

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from drone_vla.flight_validation import validate_trace
from drone_vla.missions import ROOT, Mission, compile_mission
from drone_vla.synthetic import source_provenance
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import OPTICAL_TO_RIG, Trajectory, dump_json
from flightstack_sim.numeric import NumericPlant


def controller_imports() -> None:
    path = str(ROOT / "external/flightstack/src/control")
    if path not in sys.path:
        sys.path.insert(0, path)


def configure_plant(
    plant: NumericPlant, mission: Mission, trial: dict[str, Any]
) -> None:
    physical = mission.hardware["physical"]
    plant.model.inertia = np.array(physical["inertia_kg_m2"], dtype=float)
    plant.model.tau_up = physical["motor_tau_up_s"]
    plant.model.tau_down = physical["motor_tau_down_s"]
    roll, pitch = physical["roll_arm_m"], physical["pitch_arm_m"]
    plant.model.allocation[:2] = (
        np.array([[-roll, -roll, roll, roll], [pitch, -pitch, pitch, -pitch]])
        * np.array(physical["hard_step_torque_scale"])[:, None]
    )
    plant.model.mass *= trial["mass_scale"]
    # Uncertainty affects the plant, not controller knowledge or actuator capacity.
    plant.model.allocation[:2] *= trial["authority_scale"]
    plant.model.forces[:] = plant.model.mass * plant.model.gravity / 4


class CollectionPlant(NumericPlant):
    """Shared motor model; Alex's horizontal drag only, no invented vertical drag."""

    def wrench(self, commands: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        thrust, torque = self.model.step(commands, self.dt)
        drag = self.model.mass * self.model.drag * self.v * np.array([1, 1, 0])
        return np.array([0.0, 0.0, thrust]) - self.rotation.inv().apply(drag), torque


def ignore_sample(tick: int, sample: dict[str, Any]) -> None:
    """CPU qualification has no image recorder."""


def geometric_controller(config: Any) -> Any:
    from control.geometric import GeometricController

    return GeometricController(config)


def rollout(
    mission: Mission,
    trajectory: Trajectory,
    meta: dict[str, Any],
    trial: dict[str, Any],
    plant: NumericPlant,
    observe: Callable[[int, dict[str, Any]], None] = ignore_sample,
    controller_factory: Callable[[Any], Any] = geometric_controller,
    command_slew_deg_s2: float = 30,
) -> dict[str, np.ndarray]:
    controller_imports()
    from control.geometric import GeometricConfig, Setpoint

    configure_plant(plant, mission, trial)
    rates, limits = mission.data["rates"], mission.data["limits"]
    hz = rates["physics_hz"]
    count = round(trajectory.duration * hz) + 1
    times = np.arange(count) / hz
    reference = trajectory.sample(times)
    nominal_mass = float(mission.hardware["mass"])
    maximum = nominal_mass * 9.81 * mission.hardware["TWR_max"] / 4
    config = GeometricConfig(
        mass=nominal_mass,
        dt=1 / hz,
        kp=6.0,
        kd=4.5,
        k_att=7.0,
        k_yaw=2.0,
        tilt_max=math.radians(limits["tilt_deg"] * 0.8),
        max_body_rate=math.radians(limits["body_rate_deg_s"] * 0.75),
        max_yaw_rate=math.radians(limits["body_rate_deg_s"] * 0.75),
        thrust_min=4 * plant.model.minimum,
        thrust_max=4 * maximum * limits["motor_fraction_max"],
        max_speed=limits["speed_m_s"],
        dob_tau_s=0.25,
        motor_tau_s=0.011,
    )
    controller = controller_factory(config)
    mixer = np.vstack([np.ones(4), plant.model.allocation / trial["authority_scale"]])
    # Only roll/pitch authority is perturbed in the plant.
    mixer[3] = plant.model.allocation[2]
    inverse = np.linalg.inv(mixer)
    mount = (
        Rotation.from_euler(
            "y", -mission.data["camera"]["pitch_deg"], degrees=True
        ).as_matrix()
        @ OPTICAL_TO_RIG
    )
    widths = {
        "position": (3,),
        "orientation_wxyz": (4,),
        "velocity_world": (3,),
        "angular_velocity_rig": (3,),
        "motor_forces_n": (4,),
        "motor_command": (4,),
        "requested_motor_fraction": (4,),
        "command_body_rates": (3,),
        "reference_position": (3,),
        "T_world_camera_optical": (4, 4),
        "step_index": (),
        "allocation_clipped": (),
    }
    result = {key: np.zeros((count, *shape)) for key, shape in widths.items()}
    result["t_sim"] = times
    commanded_rates = np.zeros(3)
    collective = plant.model.mass * plant.model.gravity
    for k, t in enumerate(times):
        quat = np.roll(plant.rotation.as_quat(), 1)
        yaw = Rotation.from_quat(
            np.roll(reference["orientation_wxyz"][k], -1)
        ).as_euler("ZYX")[0]
        # Analytic reference pitch is not commanded: translation dictates body tilt.
        ff = reference["acceleration_world"][k] + plant.model.drag * reference[
            "velocity_world"
        ][k] * np.array([1, 1, 0])
        command = controller.compute_command(
            plant.state(),
            Setpoint(
                reference["position"][k], reference["velocity_world"][k], float(yaw), ff
            ),
        )
        assert command.valid and np.isfinite(command.body_rates).all()
        slew = math.radians(command_slew_deg_s2) / hz
        commanded_rates += np.clip(command.body_rates - commanded_rates, -slew, slew)
        inertia = np.array(mission.hardware["physical"]["inertia_kg_m2"])
        torque = inertia * 20 * (commanded_rates - plant.w) + np.cross(
            plant.w, inertia * plant.w
        )
        collective += float(
            np.clip(command.collective_thrust - collective, -2 / hz, 2 / hz)
        )
        requested = inverse @ np.r_[collective, torque]
        forces = np.clip(requested, plant.model.minimum, maximum)
        motors = 0.07 + 0.93 * (forces - plant.model.minimum) / (
            maximum - plant.model.minimum
        )
        pose = np.eye(4)
        pose[:3, :3] = plant.rotation.as_matrix() @ mount
        pose[:3, 3] = plant.p
        values = (
            plant.p,
            quat,
            plant.v,
            plant.w,
            plant.model.forces,
            motors,
            requested / maximum,
            commanded_rates,
            reference["position"][k],
            pose,
            reference["step_index"][k],
            np.any(forces != requested),
        )
        for key, value in zip(widths, values, strict=True):
            result[key][k] = value
        observe(k, {"t_sim": t, **{key: result[key][k].copy() for key in widths}})
        if k + 1 < count:
            plant.step(motors)
    result["acceleration_world"] = np.gradient(result["velocity_world"], 1 / hz, axis=0)
    result["angular_acceleration_rig"] = np.gradient(
        result["angular_velocity_rig"], 1 / hz, axis=0
    )
    return result


def numeric_trial(
    mission: Mission, tr: Trajectory, meta: dict[str, Any], trial: dict[str, Any]
) -> dict[str, np.ndarray]:
    start = tr.points[0] + trial["initial_offset_m"]
    plant = CollectionPlant(
        Path(mission.data["hardware"]),
        start,
        float(tr.angles[0, 0]),
        1 / mission.data["rates"]["physics_hz"],
    )
    return rollout(mission, tr, meta, trial, plant)


def generate(
    suite: Path, output: Path, count: int, seed: int, names: list[str], attempts: int
) -> dict[str, Any]:
    assert count > 0 and attempts > 0
    output.mkdir(parents=True, exist_ok=False)
    suite_data = yaml.safe_load(suite.read_text())
    available = [m["id"] for m in suite_data["missions"]]
    names = names or available
    assert set(names) <= set(available)
    report: dict[str, Any] = {
        "schema": "dynamic_mission_batch_v1",
        "requested": count,
        "seed": seed,
        "suite": str(suite.resolve()),
        "suite_sha256": digest(suite),
        "source": source_provenance(),
        "controller": "pinned_geometric_with_simulated_rate_servo",
        "controller_sha256": digest(
            ROOT / "external/flightstack/src/control/control/geometric.py"
        ),
        "episodes": [],
        "failures": [],
        "training_ready": False,
        "status": "cpu_qualification_only",
    }
    missions = {name: Mission.read(suite, name) for name in names}
    signatures: set[str] = set()
    with (output / "attempts.jsonl").open("w") as log:
        for episode in range(count):
            mission = missions[names[episode % len(names)]]
            folder = output / f"episode_{episode:06d}"
            folder.mkdir()
            for attempt in range(attempts):
                trial_seed = int(
                    np.random.SeedSequence([seed, episode, attempt]).generate_state(1)[
                        0
                    ]
                )
                rejection: dict[str, Any] = {
                    "episode": episode,
                    "mission": mission.data["id"],
                    "attempt": attempt,
                    "seed": trial_seed,
                }
                try:
                    tr, meta = compile_mission(mission, trial_seed)
                    signature = sha256(
                        tr.points.tobytes()
                        + tr.angles.tobytes()
                        + tr.durations.tobytes()
                    ).hexdigest()
                    assert signature not in signatures, "duplicate reference"
                except AssertionError as exc:
                    rejection.update(
                        stage="planning", failures=[str(exc)], passed=False
                    )
                    log.write(json.dumps(rejection) + "\n")
                    log.flush()
                    continue
                trials = []
                nominal: dict[str, np.ndarray] = {}
                attempt_folder = folder / f"attempt_{attempt:03d}"
                attempt_folder.mkdir()
                tr.save(attempt_folder / "reference.npz")
                dump_json(attempt_folder / "mission.json", meta)
                for trial in mission.data["trials"]:
                    trace = numeric_trial(mission, tr, meta, trial)
                    validation = validate_trace(mission, meta, trace)
                    assert trial["name"].replace("_", "").isalnum()
                    trace_path = attempt_folder / f"trial_{trial['name']}.npz"
                    np.savez_compressed(trace_path, **trace)
                    trials.append(
                        {
                            "trial": trial,
                            "trace": str(trace_path.relative_to(folder)),
                            "trace_sha256": digest(trace_path),
                            **validation,
                        }
                    )
                    if trial["name"] == "nominal":
                        nominal = trace
                passed = all(r["passed"] for r in trials)
                rejection.update(stage="closed_loop", passed=passed, trials=trials)
                log.write(json.dumps(rejection) + "\n")
                log.flush()
                # Keep the latest failed reference and diagnostics for review as well.
                tr.save(folder / "reference.npz")
                dump_json(folder / "mission.json", meta)
                dump_json(folder / "cpu_validation.json", trials)
                dump_json(folder / "geometry.json", mission.geometry.data)
                if not passed:
                    continue
                assert nominal
                signatures.add(signature)
                np.savez_compressed(folder / "executed.npz", **nominal)
                provenance = {
                    "hardware_sha256": digest(Path(mission.data["hardware"])),
                    "scene_sha256": digest(mission.scene.path),
                    "composite_sha256": digest(mission.scene.composite),
                    "layout_sha256": digest(Path(mission.data["gate_layout"])),
                }
                entry = {
                    "folder": folder.name,
                    "mission": mission.data["id"],
                    "level": mission.data["level"],
                    "seed": trial_seed,
                    "reference_signature": signature,
                    "duration_s": tr.duration,
                    "executed_sha256": digest(folder / "executed.npz"),
                    "reference_sha256": digest(folder / "reference.npz"),
                    "provenance": provenance,
                    "cpu_passed": True,
                    "physx_passed": False,
                    "rendered_visibility_verified": False,
                }
                report["episodes"].append(entry)
                break
            else:
                report["failures"].append(
                    {
                        "episode": episode,
                        "mission": mission.data["id"],
                        "reason": "attempt_budget_exhausted",
                    }
                )
            dump_json(output / "batch_manifest.json", report)
            print(
                f"MISSION {episode + 1}/{count} accepted={len(report['episodes'])} failed={len(report['failures'])}",
                flush=True,
            )
    from drone_vla.mission_preview import preview

    preview(output)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument(
        "--suite",
        type=Path,
        default=ROOT / "configs/vla/missions/curriculum_faces.yaml",
    )
    gen.add_argument("--output", type=Path, required=True)
    gen.add_argument("--count", type=int, default=17)
    gen.add_argument("--seed", type=int, default=20261115)
    gen.add_argument("--missions", nargs="*", default=[])
    gen.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()
    started = time.monotonic()
    result = generate(
        args.suite, args.output, args.count, args.seed, args.missions, args.attempts
    )
    print(
        json.dumps(
            {
                "accepted": len(result["episodes"]),
                "failed": len(result["failures"]),
                "wall_s": time.monotonic() - started,
            }
        )
    )
    return int(bool(result["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
