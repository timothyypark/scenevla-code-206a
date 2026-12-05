"""Numerical rigid body and shared motor model. No ROS, Isaac or rate servo."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from flightstack_sim.scoring import Array

if TYPE_CHECKING:
    from control.state import StateVector


class Motors:
    """Betaflight slot order RR, FR, RL, FL; calibrated mass plus explicit priors."""

    def __init__(self, hardware: Path) -> None:
        raw = yaml.safe_load(hardware.read_text())
        self.mass = float(raw["mass"])
        self.gravity, self.drag = 9.81, float(raw["drag_coeff"])
        self.maximum = self.mass * self.gravity * float(raw["TWR_max"]) / 4
        self.minimum = float(raw["thrust_min"])
        # Archived planner profiles encode l/I using a single arm. The local
        # Archer profile includes Alex's measured rectangular body directly.
        if "physical" in raw:
            measured = raw["physical"]
            roll, pitch = measured["roll_arm_m"], measured["pitch_arm_m"]
            self.inertia = np.array(measured["inertia_kg_m2"])
            self.tau_up = measured["motor_tau_up_s"]
            self.tau_down = measured["motor_tau_down_s"]
            authority = measured["hard_step_torque_scale"]
            self.drag_axes = np.array([self.drag, self.drag, 0.0])
        else:
            roll, pitch = 0.1413, 0.1095
            self.inertia = np.diag(raw["inertia"]).copy()
            self.inertia[:2] *= np.array([roll, pitch]) / float(raw["arm_length"])
            self.tau_up, self.tau_down = 0.006, 0.011
            authority = [0.54, 0.41]
            self.drag_axes = np.full(3, self.drag)
        self.allocation = np.array(
            [
                [-roll, -roll, roll, roll],
                [pitch, -pitch, pitch, -pitch],
                np.array([1, -1, -1, 1]) * float(raw["torque_coeff"]),
            ]
        )
        # Alex's hardware evidence supplies the 0.54/0.41 delivered torque
        # factors. The affine PWM/thrust map remains an unfitted approximation.
        self.allocation[:2] *= np.array(authority)[:, None]
        self.forces = np.zeros(4)

    def step(self, commands: Array, dt: float) -> tuple[float, Array]:
        assert commands.shape == (4,) and np.isfinite(commands).all()
        assert 0 < dt <= 0.02
        # fc/init.c passes mincommand=1000 as SITL's idlePulse. Thus the
        # armed min_throttle=1070 is 0.07 on the wire, and disarmed is zero.
        fraction = np.clip((commands - 0.07) / 0.93, 0, 1)
        target = self.minimum + fraction * (self.maximum - self.minimum)
        target[commands <= 0] = 0
        # These loaded-response values are applied to force in this reduced
        # model. It is not the separately identified command->RPM plant.
        tau = np.where(target > self.forces, self.tau_up, self.tau_down)
        self.forces += (target - self.forces) * (1 - np.exp(-dt / tau))
        return float(self.forces.sum()), self.allocation @ self.forces


class NumericPlant:
    """World ENU, body FLU, quaternion wxyz; force-driven Newton/Euler plant."""

    def __init__(self, hardware: Path, position: Array, yaw: float, dt: float) -> None:
        self.model = Motors(hardware)
        self.dt, self.t = dt, 0.0
        self.disturbance_world = np.zeros(3)  # External acceleration, m/s² in ENU.
        self.p, self.v, self.w = position.copy(), np.zeros(3), np.zeros(3)
        self.rotation = Rotation.from_euler("z", yaw)
        self.specific_force = np.array([0.0, 0.0, self.model.gravity])

    def state(self) -> "StateVector":
        from control.state import StateVector

        return StateVector(
            self.p.copy(),
            self.v.copy(),
            np.roll(self.rotation.as_quat(), 1),
            self.w.copy(),
            self.t,
        )

    def wrench(self, commands: Array) -> tuple[Array, Array]:
        thrust, torque = self.model.step(commands, self.dt)
        force = np.array([0.0, 0.0, thrust]) - self.rotation.inv().apply(
            self.model.mass * (self.model.drag_axes * self.v - self.disturbance_world)
        )
        return force, torque

    def step(self, commands: Array) -> None:
        force, torque = self.wrench(commands)
        inertia = self.model.inertia
        self.w += (torque - np.cross(self.w, inertia * self.w)) / inertia * self.dt
        rotation = self.rotation * Rotation.from_rotvec(self.w * self.dt)
        assert isinstance(rotation, Rotation)
        self.rotation = rotation
        self.specific_force = force / self.model.mass
        acceleration = self.rotation.apply(self.specific_force) - [
            0.0,
            0.0,
            self.model.gravity,
        ]
        self.v += acceleration * self.dt
        self.p += self.v * self.dt
        self.t += self.dt
