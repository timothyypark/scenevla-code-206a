# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Post-run plot generation from CSV telemetry logs.

Reads a CSV log file produced by :class:`~utils.logger.CSVLogger` and
generates publication-quality PDF plots for position, orientation, velocity,
angular velocity, rotor speeds, and actions.

Plots are saved in a sibling directory named ``<log_name>_plots/``.
"""

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
from scipy.spatial.transform import Rotation as R

# TODO: Make DEFAULT_TIMESTEP configurable via CLI arg or log metadata.
DEFAULT_TIMESTEP = 0.005


def generate_plots(log_directory: str):  # noqa: C901
    """Generate PDF plots from a CSV telemetry log.

    Automatically detects which state columns are present and creates the
    corresponding figures.  If the CSV lacks a ``time`` column, one is
    synthesised using :data:`DEFAULT_TIMESTEP`.

    Args:
        log_directory: Absolute or relative path to a ``.csv`` log file.

    Raises:
        FileNotFoundError: If the path does not exist or is not a file.
        ValueError: If the file is not a CSV or is empty.
    """
    plt.style.use(["science", "ieee", "bright", "no-latex"])
    matplotlib.rcParams.update({"font.size": 6})

    if not os.path.exists(log_directory):
        raise FileNotFoundError(f"The log directory {log_directory} does not exist.")

    if not os.path.isfile(log_directory):
        raise FileNotFoundError(f"The log file {log_directory} does not exist.")

    if not log_directory.endswith(".csv"):
        raise ValueError(f"The log file {log_directory} is not a csv file.")

    if os.path.getsize(log_directory) == 0:
        raise ValueError(f"The log file {log_directory} is empty.")

    log_file_name = os.path.splitext(os.path.basename(log_directory))[0]
    plot_directory = os.path.join(os.path.dirname(log_directory), log_file_name + "_plots")
    os.makedirs(plot_directory, exist_ok=True)

    log_data = pd.read_csv(log_directory)

    if "time" not in log_data.columns:
        log_data["time"] = np.arange(0, len(log_data) * DEFAULT_TIMESTEP, DEFAULT_TIMESTEP)

    plot_position = all(col in log_data.columns for col in ["px", "py", "pz"])
    plot_orientation_from_quat = all(col in log_data.columns for col in ["qw", "qx", "qy", "qz"])
    plot_orientation_from_rot_mat = all(
        col in log_data.columns for col in ["r11", "r12", "r13", "r21", "r22", "r23", "r31", "r32", "r33"]
    )
    plot_velocity = all(col in log_data.columns for col in ["vx", "vy", "vz"])
    plot_angular_velocity = all(col in log_data.columns for col in ["wx", "wy", "wz"])
    plot_rotors_ang_vel = all(col in log_data.columns for col in ["w1", "w2", "w3", "w4"])
    plot_actions = all(col in log_data.columns for col in ["a1", "a2", "a3", "a4"])

    if plot_position:
        fig, ax = plt.subplots(3, 1)
        fig.suptitle("Position")
        ax[0].plot(log_data["time"], log_data["px"], label=r"$\mathbf{p}_{x}$")
        ax[0].set_ylabel(r"$\mathbf{p}_x$ [m]")
        ax[0].legend(title="", frameon=False, loc="best", ncol=2)
        ax[0].grid()
        ax[0].set_xlim(0, log_data["time"].max())

        ax[1].plot(log_data["time"], log_data["py"], label=r"$\mathbf{p}_{y}$")
        ax[1].set_ylabel(r"$\mathbf{p}_y$ [m]")
        ax[1].grid()
        ax[1].set_xlim(0, log_data["time"].max())

        ax[2].plot(log_data["time"], log_data["pz"], label=r"$\mathbf{p}_{z}$")
        ax[2].set_ylabel(r"$\mathbf{p}_z$ [m]")
        ax[2].grid()
        ax[2].set_xlim(0, log_data["time"].max())

        plt.xlabel("Time [s]")
        plt.tight_layout()
        plt.savefig(os.path.join(plot_directory, "position.pdf"))

    if plot_orientation_from_quat:
        log_data["roll"] = 0
        log_data["pitch"] = 0
        log_data["yaw"] = 0
        for i in range(len(log_data)):
            q = [log_data["qw"][i], log_data["qx"][i], log_data["qy"][i], log_data["qz"][i]]
            r = R.from_quat(q, scalar_first=True)
            euler = r.as_euler("XYZ", degrees=True)
            log_data["roll"][i] = euler[0]
            log_data["pitch"][i] = euler[1]
            log_data["yaw"][i] = euler[2]

        fig, ax = plt.subplots(3, 1)
        fig.suptitle("Orientation")
        ax[0].plot(log_data["time"], log_data["roll"], label=r"$\phi$")
        ax[0].set_ylabel(r"$\phi$ [deg]")
        ax[0].grid()
        ax[0].set_xlim(0, log_data["time"].max())

        ax[1].plot(log_data["time"], log_data["pitch"], label=r"$\theta$")
        ax[1].set_ylabel(r"$\theta$ [deg]")
        ax[1].grid()
        ax[1].set_xlim(0, log_data["time"].max())

        ax[2].plot(log_data["time"], log_data["yaw"], label=r"$\psi$")
        ax[2].set_ylabel(r"$\psi$ [deg]")
        ax[2].grid()
        ax[2].set_xlim(0, log_data["time"].max())
        plt.xlabel("Time [s]")
        plt.tight_layout()
        plt.savefig(os.path.join(plot_directory, "orientation_from_quat.pdf"))

    if plot_orientation_from_rot_mat:
        log_data["roll"] = 0
        log_data["pitch"] = 0
        log_data["yaw"] = 0
        for i in range(len(log_data)):
            r = np.array([
                [log_data["r11"][i], log_data["r12"][i], log_data["r13"][i]],
                [log_data["r21"][i], log_data["r22"][i], log_data["r23"][i]],
                [log_data["r31"][i], log_data["r32"][i], log_data["r33"][i]],
            ])
            euler = R.from_matrix(r).as_euler("XYZ", degrees=True)
            log_data["roll"][i] = euler[0]
            log_data["pitch"][i] = euler[1]
            log_data["yaw"][i] = euler[2]

        fig, ax = plt.subplots(3, 1)
        fig.suptitle("Orientation")
        ax[0].plot(log_data["time"], log_data["roll"], label=r"$\phi$")
        ax[0].set_ylabel(r"$\phi$ [deg]")
        ax[0].grid()
        ax[0].set_xlim(0, log_data["time"].max())

        ax[1].plot(log_data["time"], log_data["pitch"], label=r"$\theta$")
        ax[1].set_ylabel(r"$\theta$ [deg]")
        ax[1].grid()
        ax[1].set_xlim(0, log_data["time"].max())

        ax[2].plot(log_data["time"], log_data["yaw"], label=r"$\psi$")
        ax[2].set_ylabel(r"$\psi$ [deg]")
        ax[2].grid()
        ax[2].set_xlim(0, log_data["time"].max())
        plt.xlabel("Time [s]")
        plt.tight_layout()
        plt.savefig(os.path.join(plot_directory, "orientation_from_rotmat.pdf"))

    if plot_velocity:
        fig, ax = plt.subplots(3, 1)
        fig.suptitle("Velocity")
        ax[0].plot(log_data["time"], log_data["vx"], label=r"$\mathbf{v}_x$")
        ax[0].set_ylabel(r"$\mathbf{v}_x$ [m/s]")
        ax[0].grid()
        ax[0].set_xlim(0, log_data["time"].max())

        ax[1].plot(log_data["time"], log_data["vy"], label=r"$\mathbf{v}_y$")
        ax[1].set_ylabel(r"$\mathbf{v}_y$ [m/s]")
        ax[1].grid()
        ax[1].set_xlim(0, log_data["time"].max())

        ax[2].plot(log_data["time"], log_data["vz"], label=r"$\mathbf{v}_z$")
        ax[2].set_ylabel(r"$\mathbf{v}_z$ [m/s]")
        ax[2].grid()
        ax[2].set_xlim(0, log_data["time"].max())
        plt.xlabel("Time [s]")
        plt.tight_layout()
        plt.savefig(os.path.join(plot_directory, "velocity.pdf"))

    if plot_angular_velocity:
        fig, ax = plt.subplots(3, 1)
        fig.suptitle("Angular Velocity")
        ax[0].plot(log_data["time"], log_data["wx"], label=r"$\boldsymbol{\omega}_x$")
        ax[0].set_ylabel(r"$\boldsymbol{\omega}_x$ [rad/s]")
        ax[0].grid()
        ax[0].set_xlim(0, log_data["time"].max())

        ax[1].plot(log_data["time"], log_data["wy"], label=r"$\boldsymbol{\omega}_y$")
        ax[1].set_ylabel(r"$\boldsymbol{\omega}_y$ [rad/s]")
        ax[1].grid()
        ax[1].set_xlim(0, log_data["time"].max())

        ax[2].plot(log_data["time"], log_data["wz"], label=r"$\boldsymbol{\omega}_z$")
        ax[2].set_ylabel(r"$\boldsymbol{\omega}_z$ [rad/s]")
        ax[2].grid()
        ax[2].set_xlim(0, log_data["time"].max())
        plt.xlabel("Time [s]")
        plt.tight_layout()
        plt.savefig(os.path.join(plot_directory, "angular_velocity.pdf"))

    if plot_rotors_ang_vel:
        fig, ax = plt.subplots()
        fig.suptitle("Rotors Angular Velocities")
        ax.plot(log_data["time"], log_data["w1"], label=r"$\boldsymbol{w}_{1}$")
        ax.plot(log_data["time"], log_data["w2"], label=r"$\boldsymbol{w}_{2}$")
        ax.plot(log_data["time"], log_data["w3"], label=r"$\boldsymbol{w}_{3}$")
        ax.plot(log_data["time"], log_data["w4"], label=r"$\boldsymbol{w}_{4}$")
        ax.set_ylabel(r"$\boldsymbol{w}$ [rad/s]")
        ax.legend(title="", frameon=False, loc="best", ncol=3)
        ax.grid()
        ax.set_xlim(0, log_data["time"].max())

        plt.xlabel("Time [s]")
        plt.tight_layout()
        plt.savefig(os.path.join(plot_directory, "rotors_ang_vel.pdf"))

    if plot_actions:
        fig, ax = plt.subplots()
        fig.suptitle("Actions")
        ax.plot(log_data["time"], log_data["a1"], label=r"$\mathbf{a}_{1}$")
        ax.plot(log_data["time"], log_data["a2"], label=r"$\mathbf{a}_{2}$")
        ax.plot(log_data["time"], log_data["a3"], label=r"$\mathbf{a}_{3}$")
        ax.plot(log_data["time"], log_data["a4"], label=r"$\mathbf{a}_{4}$")
        ax.set_ylabel(r"$\mathbf{a}$ (normalised)")
        ax.legend(title="", frameon=False, loc="best", ncol=3)
        ax.grid()
        ax.set_xlim(0, log_data["time"].max())

        plt.xlabel("Time [s]")
        plt.tight_layout()
        plt.savefig(os.path.join(plot_directory, "actions.pdf"))
