"""Run the actual geometric controller/reference/RC mapper against a small plant.

The CTBR model approximates an already closed Betaflight rate loop. It must never
be placed downstream of real firmware motor outputs. Noise and lag are explicit
stress priors, not identified sensor or inner-loop distributions.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml
from betaflight_control.rc_mapper import RcMapper, RcMapperConfig
from control.geometric import GeometricConfig, GeometricController, TrackConfig, TrackReference
from control.state import StateVector
from scipy.spatial.transform import Rotation

from flightstack_sim.approximate import CtbrPlant, PlantConfig
from flightstack_sim.scoring import Array, Course, score


@dataclass(frozen=True)
class Scenario:
    name: str = "nominal"
    position_sigma_m: float = 0.0
    velocity_sigma_mps: float = 0.0
    attitude_sigma_deg: float = 0.0
    state_delay_s: float = 0.0
    noise_tau_s: float = 1.0
    mass_scale: float = 1.0
    thrust_scale: float = 1.0
    command_delay_s: float = 0.03
    rate_tau_s: float = 0.04
    wind_mps2: tuple[float, float, float] = (0.0, 0.0, 0.0)


SCENARIOS = {
    "nominal": Scenario(),
    "state_noise": Scenario("state_noise", 0.08, 0.08, 1.0, 0.04),
    "mass_wind": Scenario("mass_wind", mass_scale=1.15, wind_mps2=(0.4, -0.3, 0.0)),
    "delay": Scenario("delay", state_delay_s=0.06, command_delay_s=0.06, rate_tau_s=0.06),
    "combined": Scenario(
        "combined",
        0.08,
        0.08,
        1.0,
        0.04,
        mass_scale=1.1,
        thrust_scale=0.95,
        wind_mps2=(0.3, -0.2, 0.0),
    ),
    "severe_noise": Scenario("severe_noise", 0.30, 0.20, 3.0, 0.10),
}


class Observations:
    """Delayed states with correlated position, velocity and rotation error."""

    def __init__(self, scenario: Scenario, dt: float, seed: int, initial: StateVector) -> None:
        self.scenario, self.dt = scenario, dt
        steps = int(np.ceil(scenario.state_delay_s / dt))
        self.history: deque[StateVector] = deque([initial] * (steps + 1), maxlen=steps + 1)
        self.rng = np.random.default_rng(seed)
        self.error = np.zeros(9)
        self.sigmas = np.repeat(
            [
                scenario.position_sigma_m,
                scenario.velocity_sigma_mps,
                np.radians(scenario.attitude_sigma_deg),
            ],
            3,
        )

    def sample(self, state: StateVector) -> StateVector:
        self.history.append(state)
        old = self.history[0]
        rho = np.exp(-self.dt / self.scenario.noise_tau_s)
        self.error = rho * self.error + np.sqrt(1 - rho * rho) * self.sigmas * self.rng.normal(size=9)
        attitude = Rotation.from_quat(np.roll(old.orientation, -1)) * Rotation.from_rotvec(self.error[6:])
        assert isinstance(attitude, Rotation)
        return StateVector(
            old.position + self.error[:3],
            old.velocity + self.error[3:6],
            np.roll(attitude.as_quat(), 1),
            old.body_rates.copy(),
            old.stamp,
        )


def configuration(root: Path, hardware: Path) -> tuple[GeometricConfig, RcMapperConfig, PlantConfig, TrackConfig]:
    """Runtime gains with simulation-only measured mass/thrust/drag overrides."""
    data = yaml.safe_load((root / "config/aigp_drone691460/control.yaml").read_text())
    params = data["geometric_control_node"]["ros__parameters"]
    hw = yaml.safe_load(hardware.read_text())
    mass, gravity = float(hw["mass"]), float(params["gravity"])
    max_thrust = mass * gravity * float(hw["TWR_max"])
    cfg = GeometricConfig.from_dict(
        {
            **params["geometric"],
            "mass": mass,
            "gravity": gravity,
            "dt": 1 / params["control_frequency"],
            "thrust_max": min(float(params["geometric"]["thrust_max"]), max_thrust),
            "thrust_min": 4 * float(hw["thrust_min"]),
            "dob_tau_s": 0.25,
        }
    )
    mapper = RcMapperConfig.from_dict({**params["rc"], "max_thrust": max_thrust, "throttle_override": True})
    plant = PlantConfig(
        mass=mass,
        max_thrust=max_thrust,
        gravity=gravity,
        drag=float(hw["drag_coeff"]),
        tau_motor=0.011,
    )
    track_data = yaml.safe_load((root / "config/aigp_drone691460/costa_mesa.yaml").read_text())
    track_cfg = TrackConfig(**track_data["geometric_control_node"]["ros__parameters"]["track"])
    return cfg, mapper, plant, track_cfg


def run(
    root: Path,
    hardware: Path,
    track_file: Path,
    scenario: Scenario,
    seed: int = 1,
    duration: float = 180.0,
    plant_factory: Callable[..., CtbrPlant] = CtbrPlant,
) -> tuple[dict, dict[str, Array]]:
    cfg, mapper_cfg, plant_cfg, track_cfg = configuration(root, hardware)
    controller, mapper = GeometricController(cfg), RcMapper(mapper_cfg)
    track = TrackReference(track_file, track_cfg)
    substeps = max(1, int(np.ceil(cfg.dt / 0.0025)))
    plant = plant_factory(
        replace(
            plant_cfg,
            mass=plant_cfg.mass * scenario.mass_scale,
            max_thrust=plant_cfg.max_thrust * scenario.thrust_scale,
            delay=scenario.command_delay_s,
            tau_rate=scenario.rate_tau_s,
            accel_disturbance=scenario.wind_mps2,
        ),
        mapper,
        cfg.dt / substeps,
        position=track.start,
        yaw=track.start_yaw,
    )
    observer = Observations(scenario, cfg.dt, seed, plant.state())
    log: dict[str, list] = {
        key: []
        for key in (
            "t",
            "position",
            "orientation",
            "estimate",
            "reference",
            "rates",
            "thrust",
            "rc",
            "estimated_targets",
        )
    }
    error, finished_at = "", None
    for k in range(int(duration / cfg.dt) + 1):
        truth = plant.state()
        estimate = observer.sample(truth)
        try:
            reference = track.sample(estimate, k * cfg.dt)
            command = controller.compute_command(estimate, reference)
            frame = mapper.map_command(command.collective_thrust, command.body_rates)
        except ValueError as exc:
            error = str(exc)
            break
        values = (
            truth.stamp,
            truth.position,
            truth.orientation,
            estimate.position,
            reference.position,
            command.body_rates,
            command.collective_thrust,
            frame,
            track.next_gate,
        )
        for key, value in zip(log, values, strict=True):
            log[key].append(value)
        if not np.all(np.isfinite(truth.to_vector())) or np.linalg.norm(truth.position) > 100:
            error = "Plant left the finite 100 m simulation envelope"
            break
        if track.finished:
            finished_at = truth.stamp if finished_at is None else finished_at
            if truth.stamp - finished_at >= 2:
                break
        for _ in range(substeps):
            plant.step(frame)
    traces = {key: np.asarray(value, dtype=float) for key, value in log.items()}
    if len(traces["t"]) < 2:
        raise RuntimeError(f"No usable simulation trace: {error}")
    result = score(Course.read(track_file), traces["t"], traces["position"])
    result.update(
        {
            "backend": "numeric_rate_model",
            "scenario": asdict(scenario),
            "seed": seed,
            "duration_s": float(traces["t"][-1]),
            "error": error,
            "estimated_targets": track.next_gate,
            "controller": asdict(cfg),
            "plant": asdict(plant.cfg),
            "mapper": asdict(mapper_cfg),
            "hardware_sha256": sha256(hardware.read_bytes()).hexdigest(),
            "track_sha256": sha256(track_file.read_bytes()).hexdigest(),
            "truth_tracking_rms_m": float(
                np.sqrt(np.mean(np.sum((traces["position"] - traces["reference"]) ** 2, axis=1)))
            ),
            "scope": "Geometric flight code and RC quantization; approximated FC rate loop. "
            "Airborne start; no ROS node, estimator, images or actual firmware in this backend. "
            "Noise, inner-loop lag and affine throttle-to-thrust are priors. "
            "Targets follow the source map's two-lap split-S mission; this is not a competition-rule audit. "
            "Only obstacles present in the supplied map are scored.",
        }
    )
    result["passed"] = result["passed"] and not error
    return result, traces
