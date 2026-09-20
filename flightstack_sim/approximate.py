"""Approximate RC rate-loop plant and closed-loop controller regression harness.

This is the fast no-firmware test model. Betaflight SITL uses numeric.py or physx.py instead."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from betaflight_control.rc_mapper import RcMapper, RcMapperConfig
from control.geometric import GeometricConfig, GeometricController, Pattern
from control.state import StateVector


@dataclass
class PlantConfig:
    """True vehicle, as opposed to the controller's belief about it.

    Attributes:
        mass / max_thrust: True values (kg, N).
        tau_rate: Time constant of the FC rate loop's closed-loop response (s).
        tau_motor: Thrust response time constant (s).
        delay: Transport delay from RC frame to FC action (s): MSP link,
            FC RC smoothing, estimator latency lumped together.
        drag: Linear drag coefficient (1/s), force = -drag * mass * v.
        rate_bias: Constant body-rate disturbance (rad/s), e.g. a CG offset
            the rate loop's integrator has not yet removed.
        accel_disturbance: Constant inertial acceleration (m/s^2), e.g. wind.
        undo_safety_scale: Respond to what the controller asked for instead of
            what the mapper's ``safety_scale`` let onto the wire. For bench
            runs, where the limited frames go to a vehicle that stays on the
            bench and this plant stands in for the flight.
    """

    mass: float = 1.5
    max_thrust: float = 24.0
    gravity: float = 9.81
    tau_rate: float = 0.04
    tau_motor: float = 0.05
    delay: float = 0.03
    drag: float = 0.15
    rate_bias: Sequence[float] = (0.0, 0.0, 0.0)
    accel_disturbance: Sequence[float] = (0.0, 0.0, 0.0)
    undo_safety_scale: bool = False


def _quat_multiply(q, r):
    w0, x0, y0, z0 = q
    w1, x1, y1, z1 = r
    return np.array(
        [
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
        ]
    )


def _body_z(q):
    w, x, y, z = q
    return np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])


class CtbrPlant:
    """Integrates the vehicle forward from RC frames."""

    def __init__(
        self,
        config: PlantConfig,
        mapper: RcMapper,
        dt: float,
        position=(0.0, 0.0, 1.0),
        yaw: float = 0.0,
    ):
        self.cfg = config
        self.mapper = mapper
        self.dt = float(dt)
        self.p = np.asarray(position, dtype=float).copy()
        self.v = np.zeros(3)
        self.q = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        self.w = np.zeros(3)
        self.thrust = config.mass * config.gravity
        self.t = 0.0
        steps = max(1, int(round(config.delay / self.dt)))
        self._queue: deque[tuple[list[int], float | None] | None] = deque([None] * steps, maxlen=steps)

    def state(self) -> StateVector:
        return StateVector(
            position=self.p.copy(),
            velocity=self.v.copy(),
            orientation=self.q.copy(),
            body_rates=self.w.copy(),
            stamp=self.t,
        )

    def _decode(self, frame, pilot_thrust: float | None):
        """What Betaflight makes of an RC frame: rate setpoint and thrust."""
        m = self.mapper.config
        half = 0.5 * (m.stick_max_us - m.stick_min_us)
        scale = m.safety_scale if self.cfg.undo_safety_scale else 1.0

        def rate(ch, profile, sign):
            stick = (frame[ch] - m.stick_center_us) / half / scale
            return sign * np.radians(profile.rate_from_stick(stick))

        rates = np.array(
            [
                rate(m.ch_roll, m.roll_rates, m.roll_sign),
                rate(m.ch_pitch, m.pitch_rates, m.pitch_sign),
                rate(m.ch_yaw, m.yaw_rates, m.yaw_sign),
            ]
        )
        if m.throttle_override:
            throttle_us = m.min_throttle_us + (frame[m.ch_throttle] - m.min_throttle_us) / scale
            frac = self.mapper.throttle_fraction_from_us(throttle_us)
            thrust = frac * self.cfg.max_thrust
        else:
            # Throttle is the pilot's stick (override mask excludes it).
            thrust = pilot_thrust
        return rates, thrust

    def step(self, frame, pilot_thrust: float | None = None) -> None:
        """Advance one control period under an 18-channel RC frame.

        ``pilot_thrust`` (N) stands in for the pilot's throttle stick when the
        FC does not take throttle from the override.
        """
        cfg, dt = self.cfg, self.dt
        self._queue.append((list(frame), pilot_thrust))
        delayed = self._queue[0]
        if delayed is None:
            rate_cmd, thrust_cmd = np.zeros(3), cfg.mass * cfg.gravity
        else:
            rate_cmd, thrust_cmd = self._decode(*delayed)
            if thrust_cmd is None:
                thrust_cmd = cfg.mass * cfg.gravity

        self.w += (rate_cmd + np.asarray(cfg.rate_bias) - self.w) * (dt / cfg.tau_rate)
        self.thrust += (np.clip(thrust_cmd, 0.0, cfg.max_thrust) - self.thrust) * (dt / cfg.tau_motor)

        angle = np.linalg.norm(self.w) * dt
        if angle > 1e-12:
            axis = self.w / np.linalg.norm(self.w)
            dq = np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * axis))
            self.q = _quat_multiply(self.q, dq)
            self.q /= np.linalg.norm(self.q)

        acc = (
            _body_z(self.q) * self.thrust / cfg.mass
            - np.array([0.0, 0.0, cfg.gravity])
            - cfg.drag * self.v
            + np.asarray(cfg.accel_disturbance)
        )
        self.v += acc * dt
        self.p += self.v * dt
        self.t += dt


@dataclass
class SimResult:
    """Tracking metrics plus the raw traces they were computed from."""

    rms_xy: float
    max_xy: float
    rms_z: float
    max_z: float
    final_error: float
    max_tilt_deg: float
    max_rate_cmd_deg_s: float
    stick_saturation: float  # fraction of ticks with a rate stick pinned
    thrust_saturation: float  # fraction of ticks at a thrust limit
    t: np.ndarray | None = field(repr=False, default=None)
    position: np.ndarray | None = field(repr=False, default=None)
    reference: np.ndarray | None = field(repr=False, default=None)

    def summary(self) -> str:
        return (
            f"xy rms {self.rms_xy:.3f} m (max {self.max_xy:.3f}), "
            f"z rms {self.rms_z:.3f} m (max {self.max_z:.3f}), "
            f"final {self.final_error:.3f} m, tilt max {self.max_tilt_deg:.1f} deg, "
            f"rate cmd max {self.max_rate_cmd_deg_s:.0f} deg/s, "
            f"stick sat {100 * self.stick_saturation:.1f}%, "
            f"thrust sat {100 * self.thrust_saturation:.1f}%"
        )


def run_pattern(
    pattern: Pattern,
    controller_config: GeometricConfig | None = None,
    mapper_config: RcMapperConfig | None = None,
    plant_config: PlantConfig | None = None,
    settle_time: float = 3.0,
    initial_offset=(0.0, 0.0, 0.0),
) -> SimResult:
    """Track *pattern* from its anchor through the full command chain.

    The controller, the RC mapper and the frame it emits are the flight code;
    only the plant is a model. Default full-thrust simulation enables the
    disturbance observer; the aircraft pilot-assist configuration leaves it off.
    ``initial_offset`` starts the vehicle away from the anchor to exercise the transient.
    """
    controller_config = controller_config or GeometricConfig(dob_tau_s=0.25)
    controller = GeometricController(controller_config)
    mapper = RcMapper(mapper_config or RcMapperConfig(throttle_override=True))
    dt = controller_config.dt
    plant = CtbrPlant(
        plant_config or PlantConfig(),
        mapper,
        dt,
        position=pattern.anchor + np.asarray(initial_offset, dtype=float),
        yaw=pattern.yaw,
    )

    steps = int(round((pattern.duration + settle_time) / dt))
    t_log, p_log, r_log = np.zeros(steps), np.zeros((steps, 3)), np.zeros((steps, 3))
    tilt = rate_cmd = 0.0
    stick_sat = thrust_sat = 0
    m = mapper.config
    for k in range(steps):
        t = k * dt
        state = plant.state()
        ref = pattern.sample(t)
        command = controller.compute_command(state, ref)
        frame = mapper.map_command(command.collective_thrust, command.body_rates)
        plant.step(frame)

        t_log[k], p_log[k], r_log[k] = t, state.position, ref.position
        w, x, y, _ = state.orientation
        tilt = max(tilt, np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))
        rate_cmd = max(rate_cmd, np.degrees(np.abs(command.body_rates).max()))
        sticks = [frame[m.ch_roll], frame[m.ch_pitch], frame[m.ch_yaw]]
        stick_sat += any(s in (int(m.stick_min_us), int(m.stick_max_us)) for s in sticks)
        thrust_sat += command.collective_thrust in (
            controller_config.thrust_min,
            controller_config.thrust_max,
        )

    err = p_log - r_log
    exy = np.linalg.norm(err[:, :2], axis=1)
    return SimResult(
        rms_xy=float(np.sqrt(np.mean(exy**2))),
        max_xy=float(np.max(exy)),
        rms_z=float(np.sqrt(np.mean(err[:, 2] ** 2))),
        max_z=float(np.abs(err[:, 2]).max()),
        final_error=float(np.linalg.norm(err[-1])),
        max_tilt_deg=float(tilt),
        max_rate_cmd_deg_s=float(rate_cmd),
        stick_saturation=stick_sat / steps,
        thrust_saturation=thrust_sat / steps,
        t=t_log,
        position=p_log,
        reference=r_log,
    )


def main() -> int:
    """Run the existing gate-flight regression CLI alongside the merged pattern harness."""
    import argparse
    import json
    import subprocess
    from pathlib import Path

    from flightstack_sim.flight import SCENARIOS, run
    from flightstack_sim.report import write_viewer
    from flightstack_sim.scoring import Course

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--hardware", type=Path)
    parser.add_argument("--track", type=Path)
    parser.add_argument("--scenario", choices=[*SCENARIOS, "suite"], default="nominal")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--duration", type=float, default=180)
    parser.add_argument("--output", type=Path, default=Path("runs/geometric_validation"))
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be finite and positive")
    root = args.root.resolve()
    hardware = args.hardware or root / "calibrations/aigp_drone691460/dynamics/archer_b2_hw.yaml"
    track = args.track or root / "config/perception/gate_map.yaml"
    course = Course.read(track)
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    scenarios = (
        [s for name, s in SCENARIOS.items() if name != "severe_noise"]
        if args.scenario == "suite"
        else [SCENARIOS[args.scenario]]
    )
    for scenario in scenarios:
        for seed in args.seeds:
            result, traces = run(root, hardware, track, scenario, seed, args.duration)
            result["source_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            result["source_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root))
            name = f"{scenario.name}-{seed}"
            (args.output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
            np.savez_compressed(args.output / f"{name}.npz", allow_pickle=False, **traces)
            write_viewer(args.output / f"{name}.html", result, traces, course)
            results.append(result)
            print(
                f"{'PASS' if result['passed'] else 'FAIL'} {name}: "
                f"{result['targets_passed']}/{result['targets_required']} targets, "
                f"clearance={result['minimum_body_clearance_m']}, collisions={result['collisions']}, "
                f"{result['duration_s']:.2f} s {result['error']}",
                flush=True,
            )
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
