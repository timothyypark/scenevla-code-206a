"""Pin and qualify Ben's acados v7 controller before admitting collection flights."""

import argparse
import importlib
import math
import os
import site
import sys
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from drone_vla.flight_collection import CollectionPlant, controller_imports, rollout
from drone_vla.flight_validation import validate_trace
from drone_vla.missions import ROOT, Mission, compile_mission
from drone_vla.mpcc_probe import HybridProbe
from drone_vla.synthetic import source_provenance
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import dump_json

SOURCE_COMMIT = "01db15d5b78bff8ffee093cb4a55f9f74ca994b8"
SOURCE_ROOT = ROOT / "external/ben_acados"


def prepare_imports() -> None:
    controller_imports()
    site.addsitedir(str(ROOT / "external/acados_python"))
    assert (SOURCE_ROOT / "SOURCE_COMMIT").read_text().strip() == SOURCE_COMMIT
    for p in (
        ROOT / "external/acados_python",
        SOURCE_ROOT / "src/mpcc_control",
        SOURCE_ROOT / "src/mpcc_sim",
    ):
        sys.path.insert(0, str(p))
    os.environ["ACADOS_SOURCE_DIR"] = str(ROOT / "external/acados")
    os.environ["TERA_PATH"] = str(ROOT / "external/acados/bin/t_renderer")
    os.environ["OMP_NUM_THREADS"] = "1"


class AcadosHybrid(HybridProbe):
    """The upstream nonlinear solver with the existing phase/stop supervisor."""

    def __init__(
        self,
        config: Any,
        mission: Mission,
        trajectory: Any,
        meta: dict[str, Any],
        tuning: dict[str, float],
        work: Path,
    ) -> None:
        self.work: Path = work
        self.faults: list[dict[str, Any]] = []
        self.solve_records: list[dict[str, Any]] = []
        self.aborted: bool = False
        self.abort_position: np.ndarray = np.zeros(3)
        self.abort_yaw: float = 0.0
        self.mission: Mission = mission
        super().__init__(config, mission, trajectory, meta, tuning)

    def path_controller(
        self,
        mission: Mission,
        phase: dict[str, Any],
        path: np.ndarray,
        tuning: dict[str, float],
    ) -> Any:
        module: Any = importlib.import_module("mpcc_control.acados_controller")
        folder = self.work / f"phase_{len(self.controllers):03d}"
        folder.mkdir(parents=True)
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
        np.savetxt(folder / "path.csv", dense, delimiter=",")
        target = phase["target"]
        center = target["center"] if target else path[-1].tolist()
        (folder / "target.yaml").write_text(
            yaml.safe_dump(
                {"gate_center_z_offset": 0, "gates": {1: {"pos": center, "yaw": 0}}}
            )
        )
        width, height = mission.data["camera"]["resolution"]
        hfov = mission.data["camera"]["hfov_deg"]
        vfov = math.degrees(
            2 * math.atan(math.tan(math.radians(hfov) / 2) * height / width)
        )
        overrides = {
            "mpc_N": 20,
            "mpc_dt": 1 / tuning["control_hz"],
            "tau_rate": 0.05,
            "rate_taus": [0.05, 0.05, 0.05],
            "rotor_limits": False,
            "isaac_rate_taus": False,
            "vstar_floor": tuning["speed"],
            "start_lead_m": 0.02,
            "stall_kick_m": 0,
            "a_theta_max": 0.2,
            "dT_max": 2.0,
            "dw_max": math.radians(30),
            "w_contour": tuning["w_contour"],
            "w_lag": 40.0,
            "w_progress": 0.1,
            "w_vref": 100.0,
            "w_perception": tuning["w_perception"],
            "cam_hfov_deg": hfov,
            "cam_vfov_deg": vfov,
            "corridor_halfwidth": 0.03,
            "rti": bool(tuning["rti"]),
            "drag": mission.hardware["mass"] * mission.hardware["drag_coeff"],
        }
        ctrl = module.AcadosV7Controller(
            hardware_yaml=mission.data["hardware"],
            path_csv=folder / "path.csv",
            gate_map_yaml=folder / "target.yaml",
            cam_uptilt_deg=mission.data["camera"]["pitch_deg"],
            aim=bool(target),
            aim_objective="gate",
            aim_gate_index=0 if target else None,
            aim_lookahead_m=1.0,
            aim_rate_max_deg_s=12.0,
            speed_m_s=tuning["speed"],
            thrust_twr_cap=1.15,
            rate_max_deg_s=15.0,
            v7_overrides=overrides,
            tmp_dir=str(folder.resolve()),
        )
        # Public OCP configuration: use centimetre-scale geometry in our small scene.
        # The source constructor does not forward these two configuration fields.
        ctrl.mcfg.path_ds = 0.02
        ctrl.mcfg.path_pad = 0.2
        ctrl.warm_build()
        dump_json(
            folder / "configuration.json",
            {
                "source_commit": SOURCE_COMMIT,
                "overrides": overrides,
                "path_ds": 0.02,
                "path_pad": 0.2,
                "target": target,
            },
        )
        return ctrl

    def compute_command(self, state: Any, reference: Any) -> Any:
        from control.geometric import Setpoint
        from scipy.spatial.transform import Rotation

        if self.aborted:
            command = self.hold.compute_command(
                state,
                Setpoint(self.abort_position, np.zeros(3), self.abort_yaw, np.zeros(3)),
            )
            index = min(
                int(np.searchsorted(self.end_times, state.stamp, side="right")),
                len(self.paths) - 1,
            )
            self.records.append(
                {
                    "phase": index,
                    "mpcc_active": False,
                    "projection": self.abort_position.copy(),
                    "endpoint_error_m": float(
                        np.linalg.norm(state.position - self.paths[index][-1])
                    ),
                }
            )
            self.tick += 1
            return command
        started = time.perf_counter()
        command = super().compute_command(state, reference)
        active = bool(self.records[-1]["mpcc_active"])
        if active:
            diag = self.controllers[self.phase_index].get_diagnostics()
            if (self.tick - 1) % self.control_stride == 0:
                self.solve_records.append(
                    {
                        "t_sim": state.stamp,
                        "wall_s": time.perf_counter() - started,
                        **diag,
                    }
                )
        speed = float(np.linalg.norm(state.velocity))
        error = float(np.linalg.norm(state.position - self.records[-1]["projection"]))
        fault = (
            "invalid_solver_command"
            if not command.valid
            else "tracking_envelope"
            if error > self.mission.data["limits"]["tracking_m"]
            else "speed_envelope"
            if speed > self.mission.data["limits"]["speed_m_s"]
            else ""
        )
        if fault:
            self.faults.append(
                {
                    "t_sim": state.stamp,
                    "reason": fault,
                    "path_error_m": error,
                    "speed_m_s": speed,
                }
            )
            self.aborted = True
            self.abort_position = state.position.copy()
            self.abort_yaw = float(
                Rotation.from_quat(np.roll(state.orientation, -1)).as_euler("ZYX")[0]
            )
            self.hold.reset()
            return self.hold.compute_command(
                state,
                Setpoint(self.abort_position, np.zeros(3), self.abort_yaw, np.zeros(3)),
            )
        return command


def qualify(output: Path, names: list[str], tuning_index: int) -> dict[str, Any]:
    prepare_imports()
    output.mkdir(parents=True, exist_ok=False)
    tunings = [
        {
            "speed": 0.15,
            "control_hz": 20.0,
            "w_contour": 200.0,
            "w_perception": 80.0,
            "rti": 1.0,
        },
        {
            "speed": 0.15,
            "control_hz": 20.0,
            "w_contour": 800.0,
            "w_perception": 40.0,
            "rti": 0.0,
        },
        {
            "speed": 0.10,
            "control_hz": 20.0,
            "w_contour": 2000.0,
            "w_perception": 20.0,
            "rti": 0.0,
        },
    ]
    report: dict[str, Any] = {
        "schema": "acados_admission_v1",
        "adaptation_patch_sha256": digest(
            ROOT / "patches/acados_collection_speed.patch"
        ),
        "solver": {
            "acados_commit": "43354449192aa51557abda37d1bc17d907077354",
            "casadi": "3.7.2",
            "compatibility": "Required for upstream SX spline calls; outside acados v0.4 advertised CasADi version list. Runtime checks are not a vendor support claim.",
        },
        "source_commit": SOURCE_COMMIT,
        "source": source_provenance(),
        "source_hashes": {
            str(p.relative_to(SOURCE_ROOT)): digest(p)
            for p in SOURCE_ROOT.glob("src/mpcc_control/mpcc_control/**/*.py")
        },
        "results": [],
        "collection_admitted": False,
    }
    for name in names:
        mission = Mission.read(
            ROOT / "configs/vla/missions/curriculum_faces.yaml", name
        )
        for i in [tuning_index] if tuning_index >= 0 else range(len(tunings)):
            tuning = tunings[i]
            # Allocate enough phase time for this controller's cruise speed and
            # braking; do not reject it against a faster camera-only schedule.
            mission.data["reference"]["speed_m_s"] = 0.6 * tuning["speed"]
            tr, meta = compile_mission(mission, 57)
            for trial in mission.data["trials"]:
                folder = output / f"{name}_{i}_{trial['name']}"
                folder.mkdir()
                tr.save(folder / "reference.npz")
                dump_json(folder / "mission.json", meta)
                policies: list[AcadosHybrid] = []

                def factory(
                    config: Any,
                    mission: Mission = mission,
                    tr: Any = tr,
                    meta: dict[str, Any] = meta,
                    tuning: dict[str, float] = tuning,
                    folder: Path = folder,
                    policies: list[AcadosHybrid] = policies,
                ) -> AcadosHybrid:
                    ctrl = AcadosHybrid(config, mission, tr, meta, tuning, folder)
                    policies.append(ctrl)
                    return ctrl

                plant = CollectionPlant(
                    Path(mission.data["hardware"]),
                    tr.points[0] + trial["initial_offset_m"],
                    float(tr.angles[0, 0]),
                    1 / 480,
                )
                result: dict[str, Any] = {
                    "mission": name,
                    "tuning": tuning,
                    "trial": trial,
                    "folder": folder.name,
                    "passed": False,
                }
                try:
                    trace = rollout(
                        mission,
                        tr,
                        meta,
                        trial,
                        plant,
                        controller_factory=factory,
                        command_slew_deg_s2=60,
                    )
                    policy = policies[0]
                    trace["timed_reference_position"] = trace[
                        "reference_position"
                    ].copy()
                    trace["reference_position"] = np.array(
                        [r["projection"] for r in policy.records]
                    )
                    trace["mpcc_active"] = np.array(
                        [r["mpcc_active"] for r in policy.records]
                    )
                    np.savez_compressed(folder / "physics.npz", **trace)
                    validation = validate_trace(mission, meta, trace)
                    deadlines = [
                        p["id"]
                        for p in meta["phases"]
                        if policy.records[
                            min(
                                len(policy.records) - 1,
                                max(0, round(p["end_s"] * 480) - 1),
                            )
                        ]["endpoint_error_m"]
                        > mission.data["limits"]["terminal_position_m"]
                    ]
                    result.update(
                        validation=validation,
                        faults=policy.faults,
                        deadline_failures=deadlines,
                        passed=validation["passed"]
                        and not policy.faults
                        and not deadlines,
                        trace_sha256=digest(folder / "physics.npz"),
                    )
                    dump_json(folder / "solver.json", policy.solve_records)
                except (
                    RuntimeError,
                    ImportError,
                    AssertionError,
                    OSError,
                    ValueError,
                    TypeError,
                    AttributeError,
                ) as exc:
                    result["error"] = f"{type(exc).__name__}: {exc}"
                dump_json(folder / "report.json", result)
                report["results"].append(result)
                dump_json(output / "report.json", report)
                print(
                    "ACADOS_TRIAL",
                    name,
                    i,
                    trial["name"],
                    result["passed"],
                    result.get("error", result.get("faults")),
                    flush=True,
                )
                if "error" in result:
                    return report
    report["cpu_candidate_tunings"] = [
        t
        for t in tunings
        if any(r["tuning"] == t for r in report["results"])
        and all(r["passed"] for r in report["results"] if r["tuning"] == t)
    ]
    dump_json(output / "report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--missions", nargs="+", default=["approach_dog", "gate_pass"])
    parser.add_argument("--tuning", type=int, default=-1, choices=[-1, 0, 1, 2])
    args = parser.parse_args()
    report = qualify(args.output, args.missions, args.tuning)
    return int(not report.get("cpu_candidate_tunings"))


if __name__ == "__main__":
    raise SystemExit(main())
