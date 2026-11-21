"""Bounded evaluation of Ben Finch's pinned perception-aware path controller.

MPCC owns path progress. Geometric control handles holds and endpoint braking.
This experiment does not enable MPCC for collection or certify its execution.
"""

import argparse
import math
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import BPoly
from scipy.spatial.transform import Rotation

from drone_vla.flight_collection import CollectionPlant, controller_imports, rollout
from drone_vla.flight_validation import validate_trace
from drone_vla.missions import ROOT, Mission, compile_mission
from drone_vla.synthetic import source_provenance
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import Trajectory, dump_json

MPCC_COMMIT = "cbb6a31f285ec80ec27d9a456265d173662aca01"
MPCC_ROOT = ROOT / "external/ben_mpcc/src/control/perception_aware_mpc_ben/mpcc_sim"


def project_path(position: np.ndarray, path: np.ndarray) -> np.ndarray:
    delta = np.diff(path, axis=0)
    fraction = np.clip(
        np.sum((position - path[:-1]) * delta, axis=1)
        / np.maximum(np.sum(delta * delta, axis=1), 1e-12),
        0,
        1,
    )
    candidates = path[:-1] + fraction[:, None] * delta
    return candidates[np.argmin(np.linalg.norm(candidates - position, axis=1))]


class HybridProbe:
    """Whole paths per phase, conservative endpoint handoff, explicit deadlines."""

    def __init__(
        self,
        config: Any,
        mission: Mission,
        trajectory: Trajectory,
        meta: dict[str, Any],
        tuning: dict[str, float],
    ) -> None:
        from control.geometric import GeometricController

        self.hold: GeometricController = GeometricController(config)
        self.dt: float = config.dt
        self.tick: int = 0
        self.phase_index: int = -1
        self.braking: bool = False
        self.brake_started: float = 0.0
        self.brake_duration: float = 2.5
        self.brake_curve: BPoly = BPoly.from_derivatives(
            [0, 1], [[np.zeros(3)], [np.zeros(3)]]
        )
        self.control_stride: int = round(1 / self.dt / tuning["control_hz"])
        self.command: Any = None
        self.paths: list[np.ndarray] = []
        self.controllers: list[Any] = []
        self.records: list[dict[str, Any]] = []
        self.trajectory: Trajectory = trajectory
        self.end_times: np.ndarray = np.array([p["end_s"] for p in meta["phases"]])
        for index, phase in enumerate(meta["phases"]):
            segments = np.flatnonzero(trajectory.steps == index)
            path = trajectory.points[np.r_[segments, segments[-1] + 1]]
            path = path[
                np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-8]
            ]
            self.paths.append(path)
            self.controllers.append(
                self.path_controller(mission, phase, path, tuning)
                if len(path) > 1
                else self.hold
            )

    def path_controller(
        self,
        mission: Mission,
        phase: dict[str, Any],
        path: np.ndarray,
        tuning: dict[str, float],
    ) -> Any:
        from mpcc_sim.aim import FlightConfig, build_controller

        width, height = mission.data["camera"]["resolution"]
        hfov = mission.data["camera"]["hfov_deg"]
        vfov = math.degrees(
            2 * math.atan(math.tan(math.radians(hfov) / 2) * height / width)
        )
        target = phase["target"]
        cfg = FlightConfig(
            cam_uptilt_deg=mission.data["camera"]["pitch_deg"],
            mass_kg=mission.hardware["mass"],
            gravity=9.81,
            control_rate_hz=tuning["control_hz"],
            speed_m_s=tuning["speed"],
            thrust_twr_cap=1.15,
            rate_max_deg_s=18.75,
            tilt_max_deg=8,
            margin_m=mission.data["limits"]["tracking_m"],
            k_att=7,
            k_yaw=2,
            tau_actuator_design=tuning["lag"],
            lookahead_min=tuning["lookahead"],
            lookahead_gain=0.1,
            aim_gates=np.array([target["center"]]) if target else None,
            cam_hfov_deg=hfov,
            cam_vfov_deg=vfov,
            aim_rate_max_deg_s=12,
        )
        ctrl = build_controller(cfg)
        ctrl.cfg["v_start"] = 0
        ctrl.a_max_xy = tuning["acceleration"]
        ctrl.a_max_z = tuning["acceleration"]
        if len(path) > 1:
            dense = np.concatenate(
                [
                    np.linspace(
                        a,
                        b,
                        max(4, math.ceil(np.linalg.norm(b - a) / 0.02)),
                        endpoint=False,
                    )
                    for a, b in pairwise(path)
                ]
                + [path[-1:]]
            )
            ctrl.set_path(dense)
            ctrl.reset()
        return ctrl

    def compute_command(self, state: Any, reference: Any) -> Any:
        from control.geometric import Setpoint

        t = self.tick * self.dt
        index = min(
            int(np.searchsorted(self.end_times, t, side="right")), len(self.paths) - 1
        )
        if index != self.phase_index:
            self.phase_index = index
            self.braking = False
            self.command = None
        path, controller = self.paths[index], self.controllers[index]
        stationary = len(path) == 1
        endpoint_error = float(np.linalg.norm(state.position - path[-1]))
        if (
            not stationary
            and not self.braking
            and controller.get_diagnostics().get("theta", 0)
            > 0.5 * float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            and endpoint_error < 0.20
        ):
            self.braking = True
            self.brake_started = t
            self.hold.reset()
            self.brake_curve = BPoly.from_derivatives(
                [0, self.brake_duration],
                [
                    [state.position, state.velocity, np.zeros(3)],
                    [path[-1], np.zeros(3), np.zeros(3)],
                ],
            )
        if stationary or self.braking:
            if self.braking:
                elapsed = min(t - self.brake_started, self.brake_duration)
                position, velocity, acceleration = (
                    self.brake_curve(elapsed, nu=i) for i in range(3)
                )
                yaw = Rotation.from_quat(
                    np.roll(
                        self.trajectory.sample(np.array([self.end_times[index]]))[
                            "orientation_wxyz"
                        ][0],
                        -1,
                    )
                ).as_euler("ZYX")[0]
                command = self.hold.compute_command(
                    state, Setpoint(position, velocity, float(yaw), acceleration)
                )
            else:
                command = self.hold.compute_command(state, reference)
        else:
            if self.tick % self.control_stride == 0 or self.command is None:
                self.command = controller.compute_command(state)
            command = self.command
        self.records.append(
            {
                "phase": index,
                "mpcc_active": not stationary and not self.braking,
                "projection": path[0]
                if stationary
                else project_path(state.position, path),
                "endpoint_error_m": endpoint_error,
            }
        )
        self.tick += 1
        return command


def probe(suite: Path, output: Path, names: list[str]) -> dict[str, Any]:
    controller_imports()
    sys.path.insert(0, str(MPCC_ROOT))
    assert (MPCC_ROOT / "mpcc_sim/aim.py").exists(), "Run scripts/setup_vla_mpcc.sh"
    assert (ROOT / "external/ben_mpcc/SOURCE_COMMIT").read_text().strip() == MPCC_COMMIT
    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "source_commit": MPCC_COMMIT,
        "source": source_provenance(),
        "suite_sha256": digest(suite),
        "collection_admitted": False,
        "source_hashes": {
            str(p.relative_to(MPCC_ROOT)): digest(p)
            for p in sorted(MPCC_ROOT.rglob("*.py"))
        },
        "scope": "CPU experiment; MPCC path progress, geometric stops; not collection admission",
        "upstream_aim_caveat": "Upstream count objective retains its cruise-pitch prior; actual rendered attention must be checked independently.",
        "results": [],
    }
    tunings = [
        {
            "speed": 0.15,
            "lag": 0.10,
            "lookahead": 0.02,
            "acceleration": 0.5,
            "control_hz": 60,
            "command_slew_deg_s2": 60,
        },
        {
            "speed": 0.20,
            "lag": 0.10,
            "lookahead": 0.04,
            "acceleration": 0.5,
            "control_hz": 120,
            "command_slew_deg_s2": 90,
        },
        {
            "speed": 0.15,
            "lag": 0.15,
            "lookahead": 0.08,
            "acceleration": 0.8,
            "control_hz": 60,
            "command_slew_deg_s2": 90,
        },
    ]
    for name in names:
        mission = Mission.read(suite, name)
        tr, meta = compile_mission(mission, 57)
        for i, tuning in enumerate(tunings):
            for trial in mission.data["trials"]:
                plant = CollectionPlant(
                    Path(mission.data["hardware"]),
                    tr.points[0] + trial["initial_offset_m"],
                    float(tr.angles[0, 0]),
                    1 / mission.data["rates"]["physics_hz"],
                )
                policies: list[HybridProbe] = []

                def factory(
                    config: Any,
                    mission: Mission = mission,
                    tr: Trajectory = tr,
                    meta: dict[str, Any] = meta,
                    tuning: dict[str, float] = tuning,
                    policies: list[HybridProbe] = policies,
                ) -> HybridProbe:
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
                    command_slew_deg_s2=tuning["command_slew_deg_s2"],
                )
                records = policies[0].records
                trace["timed_reference_position"] = trace["reference_position"].copy()
                trace["reference_position"] = np.array(
                    [r["projection"] for r in records]
                )
                trace["mpcc_active"] = np.array([r["mpcc_active"] for r in records])
                validation = validate_trace(mission, meta, trace)
                deadlines = []
                for j, phase in enumerate(meta["phases"]):
                    k = min(
                        len(records) - 1, max(0, round(phase["end_s"] / plant.dt) - 1)
                    )
                    if (
                        records[k]["endpoint_error_m"]
                        > mission.data["limits"]["terminal_position_m"]
                    ):
                        deadlines.append(phase["id"])
                folder = output / f"{name}_{i}_{trial['name']}"
                folder.mkdir()
                np.savez_compressed(folder / "physics.npz", **trace)
                tr.save(folder / "reference.npz")
                dump_json(folder / "mission.json", meta)
                result = {
                    "mission": name,
                    "tuning": tuning,
                    "trial": trial,
                    "deadline_failures": deadlines,
                    "mpcc_fraction": float(trace["mpcc_active"].mean()),
                    "trace_sha256": digest(folder / "physics.npz"),
                    "validation": validation,
                    "passed": validation["passed"] and not deadlines,
                }
                report["results"].append(result)
                dump_json(folder / "report.json", result)
                dump_json(output / "report.json", report)
                print(
                    "MPCC_PROBE",
                    name,
                    i,
                    trial["name"],
                    result["passed"],
                    validation["failures"],
                    deadlines,
                    flush=True,
                )
    report["cpu_candidate_tunings"] = [
        tuning
        for tuning in tunings
        if all(r["passed"] for r in report["results"] if r["tuning"] == tuning)
    ]
    dump_json(output / "report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        type=Path,
        default=ROOT / "configs/vla/missions/curriculum_faces.yaml",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--missions", nargs="+", default=["approach_dog", "gate_pass"])
    args = parser.parse_args()
    report = probe(args.suite, args.output, args.missions)
    return int(not report["cpu_candidate_tunings"])


if __name__ == "__main__":
    raise SystemExit(main())
