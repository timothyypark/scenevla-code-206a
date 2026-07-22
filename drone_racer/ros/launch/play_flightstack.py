# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Isaac Lab <-> main_flightstack integration script.

Bridges the Isaac Lab drone-racing simulation with the main_flightstack
control pipeline. The script publishes simulated drone state on
``/localization_msg`` and target gate poses on ``/desired_pose``, then
subscribes to ``rc/override`` (``OverrideRCIn``) from the flight-stack
control node and converts those RC commands into per-motor actions for
the Isaac Lab environment.

Architecture::

                       Isaac Lab Simulator
    +-----------------------------------------------------+
    |  Physics Engine -> Drone State -> Gate Positions     |
    +-------------------------+---------------------------+
                              |
                  +-----------+-----------+
                  v                       v
        /localization_msg           /desired_pose
        (DroneState)               (DroneState)
                  |                       |
                  v                       |
    +-------------------------------------+---------+
    |        autonomous_control_node                |
    |     (PID control from main_flightstack)       |
    +-------------------------+---------------------+
                              |
                              v
                        rc/override
                       (OverrideRCIn)
                              |
                              v
                  +-----------------------+
                  |   This Script         |
                  |   (converts RC->motor)|
                  +-----------------------+

Published Topics:
    ``/localization_msg`` (``DroneState``):
        Current drone state for the control node.
    ``/desired_pose`` (``DroneState``):
        Target pose (next gate or CSV waypoint).

Subscribed Topics:
    ``rc/override`` (``OverrideRCIn``):
        Control commands from ``autonomous_control_node``.

Usage::

    python play_flightstack.py --task Isaac-Drone-Racer-A2RL-full-Play-v5 \\
        --real-time --camera
"""

import argparse

from isaaclab.app import AppLauncher
from drone_racer.utils.launcher_cli import add_isaac_launcher_args

parser = argparse.ArgumentParser(description="Isaac Lab + main_flightstack integration")
parser.add_argument("--video", action="store_true", default=False, help="Record videos")
parser.add_argument("--video_length", type=int, default=200, help="Video length in steps")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments")
parser.add_argument("--task", type=str, default=None, help="Task name")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint (optional, for comparison)")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time")
parser.add_argument("--renderer", type=str, default="RayTracedLighting",
                    choices=["RayTracedLighting", "PathTracing"], help="Renderer")
parser.add_argument("--external-planner", action="store_true", default=False,
                    help="Use external planner (main_flightstack/planning) instead of internal gate planning")
parser.add_argument("--path-csv", type=str, default=None,
                    help="Path to CSV file with sampled path (x,y,z,yaw,t). If provided, will publish these as desired poses")
parser.add_argument("--lookahead", type=float, default=2.0,
                    help="Lookahead distance for gate planning (meters)")
parser.add_argument("--rc-timeout", type=float, default=0.5,
                    help="RC command timeout before hovering (seconds)")
parser.add_argument("--camera", action="store_true", default=False,
                    help="Enable camera and stream to /camera/image_raw")

add_isaac_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video or args_cli.camera:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import csv
import math
import time

import gymnasium as gym
import numpy as np
import torch

import rclpy
from rclpy.executors import SingleThreadedExecutor

from isaac_sim_bridge.bridge_node import IsaacFlightstackBridge
from isaac_sim_bridge.rc_utils import RCBuffer, load_sim_config, rc_channels_to_motor_actions

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab_tasks.utils import parse_env_cfg

import drone_racer  # noqa: F401


def get_gate_target_from_env(env) -> tuple:
    """Extract the next gate position and yaw from the environment's command manager.

    Args:
        env: The unwrapped IsaacLab environment with a ``command_manager``.

    Returns:
        Tuple of ``(gate_position, gate_yaw)`` where *gate_position* is a
        3-element numpy array and *gate_yaw* is a float (radians), or
        ``(None, None)`` if unavailable.
    """
    try:
        if hasattr(env, 'command_manager'):
            cmd_term = env.command_manager.get_term("target")
            if cmd_term is not None:
                gate_pose = cmd_term.command[0].cpu().numpy()
                gate_pos = gate_pose[:3]
                qw, qx, qy, qz = gate_pose[3], gate_pose[4], gate_pose[5], gate_pose[6]
                yaw = np.arctan2(2.0 * (qy * qz + qw * qx),
                                 qw * qw - qx * qx - qy * qy + qz * qz)
                return gate_pos, yaw
    except Exception:
        pass
    return None, None


def _load_path_csv(path_csv: str, logger) -> list | None:
    """Load waypoints from a CSV file.

    Expected columns: ``x, y, z, yaw[, t]``.

    Args:
        path_csv: Filesystem path to the CSV.
        logger: ROS logger for status messages.

    Returns:
        List of ``(x, y, z, yaw, t)`` tuples, or ``None`` on failure.
    """
    try:
        path_points = []
        with open(path_csv, newline="") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            for row in reader:
                if len(row) < 4:
                    continue
                x, y, z = float(row[0]), float(row[1]), float(row[2])
                yaw = float(row[3])
                t = float(row[4]) if len(row) > 4 else 0.0
                path_points.append((x, y, z, yaw, t))
        if not path_points:
            logger.error(f"No valid points loaded from CSV: {path_csv}")
            return None
        logger.info(f"Loaded path CSV with {len(path_points)} points: {path_csv}")
        return path_points
    except Exception as e:
        logger.error(f"Failed to load path CSV {path_csv}: {e}")
        return None


def main():
    """Run the Isaac Lab + main_flightstack integration loop.

    Initializes the Gymnasium environment and ROS 2 bridge node, optionally
    loads a CSV waypoint path, then enters the simulation loop that
    publishes state, sends desired poses, reads RC commands, and steps
    the physics engine.
    """
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt

    unwrapped_env = env.unwrapped

    rclpy.init(args=None)
    sim_cfg = load_sim_config()
    rc_buffer = RCBuffer(rc_mid=sim_cfg["rc_mid"], timeout_sec=args_cli.rc_timeout)
    ros_node = IsaacFlightstackBridge(
        rc_buffer,
        use_internal_planner=not args_cli.external_planner,
        enable_camera=args_cli.camera,
    )
    executor = SingleThreadedExecutor()
    executor.add_node(ros_node)

    obs, _ = env.reset()
    frame_count = 0

    path_points = None
    path_idx = 0
    # TODO: Make path_reached_threshold configurable via CLI argument.
    path_reached_threshold = 0.5  # meters
    if args_cli.path_csv is not None:
        path_points = _load_path_csv(args_cli.path_csv, ros_node.get_logger())

    print("\n" + "=" * 60)
    print("Isaac Lab + main_flightstack Integration")
    print("=" * 60)
    print(f"Task: {args_cli.task}")
    if path_points is not None:
        print(f"CSV Path Tracking: ENABLED ({len(path_points)} waypoints)")
    else:
        print(f"Internal planner: {'DISABLED (using external)' if args_cli.external_planner else 'ENABLED (gate following)'}")
    print(f"RC timeout: {args_cli.rc_timeout}s")
    print(f"Lookahead: {args_cli.lookahead}m")
    print()
    print("To run with main_flightstack control:")
    print("  Terminal 2: ros2 run control csv_control_node")
    if args_cli.external_planner:
        print("  Terminal 3: ros2 run planning autonomous_planning_node")
    print("=" * 60 + "\n")

    # TODO: Make status_interval configurable or remove periodic console spam.
    last_status_time = time.time()
    status_interval = 2.0

    while simulation_app.is_running():
        start_time = time.time()

        executor.spin_once(timeout_sec=0.0)

        if isinstance(obs, dict):
            if "policy" in obs:
                obs_tensor = obs["policy"]
            else:
                obs_tensor = obs[next(iter(obs))]
        else:
            obs_tensor = obs

        obs_np = obs_tensor.detach().cpu().numpy().reshape(-1)

        ros_node.publish_state(obs_np)

        if args_cli.camera:
            try:
                if hasattr(unwrapped_env, "scene") and "tiled_camera" in unwrapped_env.scene.keys():
                    cam_data = unwrapped_env.scene["tiled_camera"].data.output["rgb"]
                    cam_np = cam_data.detach().cpu().numpy().squeeze()
                    ros_node.publish_camera(cam_np, frame_count)
            except Exception:
                pass

        gate_pos = None
        if path_points is not None:
            if path_idx < len(path_points):
                target = path_points[path_idx]
                target_pos = np.array(target[0:3], dtype=np.float32)
                target_yaw = float(target[3])
                ros_node.publish_desired_pose(target_pos, target_yaw)
                pos = obs_np[0:3]
                dist = math.sqrt((pos[0] - target_pos[0])**2 + (pos[1] - target_pos[1])**2 + (pos[2] - target_pos[2])**2)
                if dist < path_reached_threshold:
                    ros_node.get_logger().info(
                        f"Waypoint {path_idx}/{len(path_points)}: "
                        f"pos=({target_pos[0]:.2f}, {target_pos[1]:.2f}, {target_pos[2]:.2f}), "
                        f"yaw={target_yaw:.3f}"
                    )
                    path_idx += 1
            else:
                last = path_points[-1]
                ros_node.publish_desired_pose(np.array(last[0:3], dtype=np.float32), float(last[3]))
        else:
            if not args_cli.external_planner:
                gate_pos, gate_yaw = get_gate_target_from_env(unwrapped_env)
                if gate_pos is not None:
                    ros_node.publish_desired_pose(gate_pos, gate_yaw)

        rc_channels, has_cmd = rc_buffer.get()

        if has_cmd:
            actions_np = rc_channels_to_motor_actions(rc_channels, sim_cfg)
        else:
            actions_np = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        device = unwrapped_env.device
        action_tensor = torch.from_numpy(actions_np).to(device).unsqueeze(0)

        with torch.inference_mode():
            obs, rew, terminated, truncated, info = env.step(action_tensor)

        frame_count += 1

        if time.time() - last_status_time > status_interval:
            pos = obs_np[0:3]
            status = "RC Control" if has_cmd else "No RC (hovering)"
            gate_str = ""
            if not args_cli.external_planner and gate_pos is not None:
                gate_str = f" | Gate: ({gate_pos[0]:.1f}, {gate_pos[1]:.1f}, {gate_pos[2]:.1f})"
            ros_node.get_logger().info(f"[Frame {frame_count}] {status} | Pos: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}){gate_str}")
            last_status_time = time.time()

        elapsed = time.time() - start_time
        sleep_time = dt - elapsed
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

        if args_cli.video and frame_count >= args_cli.video_length:
            break

    env.close()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
    simulation_app.close()
