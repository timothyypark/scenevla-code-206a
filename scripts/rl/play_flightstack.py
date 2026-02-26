# Copyright (c) 2025, George Ma
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""
Isaac Lab <-> main_flightstack Integration Script
=================================================

This script bridges Isaac Lab simulation with the main_flightstack control pipeline.

Architecture:
                   Isaac Lab Simulator
    ┌─────────────────────────────────────────────────┐
    │  Physics Engine → Drone State → Gate Positions  │
    └─────────────────────┬───────────────────────────┘
                          │
              ┌───────────┴───────────┐
              ▼                       ▼
    /localization_msg           /desired_pose
    (DroneState)               (DroneState)
              │                       │
              ▼                       │
    ┌─────────────────────────────────┴───────┐
    │        autonomous_control_node          │
    │     (PID control from main_flightstack) │
    └─────────────────────┬───────────────────┘
                          │
                          ▼
                    rc/override
                   (OverrideRCIn)
                          │
                          ▼
              ┌───────────────────────┐
              │   This Script         │
              │   (converts RC→motor) │
              └───────────────────────┘

Topics Published:
    /localization_msg (DroneState) - Current drone state for control node
    /desired_pose (DroneState) - Target pose (if internal planning enabled)

Topics Subscribed:
    rc/override (OverrideRCIn) - Control commands from autonomous_control_node
"""

import argparse
from isaaclab.app import AppLauncher

# from isaac_drone_racer.scripts.rl.play_ros import rc_to_actions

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

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video or args_cli.camera:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import time
import numpy as np
import torch
import csv
import math

import gymnasium as gym

# ROS 2 imports
import rclpy
from rclpy.executors import SingleThreadedExecutor

# Bridge and utilities from main_flightstack's isaac_sim_bridge package.
# Requires: source main_flightstack/install/setup.bash  (puts package on PYTHONPATH)
from isaac_sim_bridge.bridge_node import IsaacFlightstackBridge
from isaac_sim_bridge.rc_utils import RCBuffer, load_sim_config, rc_channels_to_motor_actions

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab_tasks.utils import parse_env_cfg

import tasks  # noqa: F401


def get_gate_target_from_env(env) -> tuple:
    """
    Extract next gate position from the environment's command manager.
    Returns (gate_position, gate_yaw) or (None, None) if not available.
    
    Args:
        env: The unwrapped IsaacLab environment
    """
    try:
        if hasattr(env, 'command_manager'):
            cmd_term = env.command_manager.get_term("target")
            if cmd_term is not None:
                # command is [x, y, z, qw, qx, qy, qz]
                gate_pose = cmd_term.command[0].cpu().numpy()
                gate_pos = gate_pose[:3]
                # Extract yaw from quaternion (qw, qx, qy, qz)
                qw, qx, qy, qz = gate_pose[3], gate_pose[4], gate_pose[5], gate_pose[6]
                yaw = np.arctan2(2.0 * (qy * qz + qw * qx), 
                                 qw * qw - qx * qx - qy * qy + qz * qz)
                return gate_pos, yaw
    except Exception as e:
        pass
    return None, None


def main():
    """Main function integrating Isaac Lab with main_flightstack control."""
    
    # Parse environment config
    env_cfg = parse_env_cfg(
        args_cli.task, 
        device=args_cli.device, 
        num_envs=args_cli.num_envs, 
        use_fabric=not args_cli.disable_fabric
    )
    
    # Create environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    
    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt
    
    # Get the unwrapped env for accessing scene
    unwrapped_env = env.unwrapped
    
    # Initialize ROS 2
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
    
    # Reset environment
    obs, _ = env.reset()
    frame_count = 0

    # If user provided a path CSV, load it
    path_points = None
    path_idx = 0
    path_reached_threshold = 0.5  # meters
    if args_cli.path_csv is not None:
        print(f"[CSV] Loading path from: {args_cli.path_csv}")
        try:
            path_points = []
            with open(args_cli.path_csv, newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                print(f"[CSV] Header: {header}")
                for row in reader:
                    if len(row) < 4:
                        continue
                    x = float(row[0])
                    y = float(row[1])
                    z = float(row[2])
                    yaw = float(row[3])
                    t = float(row[4]) if len(row) > 4 else 0.0
                    path_points.append((x, y, z, yaw, t))
            if len(path_points) == 0:
                path_points = None
                print(f"[CSV] ERROR: No valid points loaded from CSV")
            else:
                print(f"[CSV] SUCCESS: Loaded {len(path_points)} points")
                print(f"[CSV] First point: {path_points[0]}")
                print(f"[CSV] Last point: {path_points[-1]}")
                ros_node.get_logger().info(f"Loaded path CSV with {len(path_points)} points: {args_cli.path_csv}")
        except Exception as e:
            print(f"[CSV] ERROR: Failed to load CSV: {e}")
            ros_node.get_logger().error(f"Failed to load path CSV {args_cli.path_csv}: {e}")
            path_points = None
    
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
    
    # Track control status
    last_status_time = time.time()
    status_interval = 2.0  # Print status every 2 seconds
    
    # Main simulation loop
    while simulation_app.is_running():
        start_time = time.time()
        
        # Process ROS callbacks
        executor.spin_once(timeout_sec=0.0)
        
        # Extract observation as numpy array
        # obs is a dict with "policy" key containing the stacked observations
        if isinstance(obs, dict):
            if "policy" in obs:
                obs_tensor = obs["policy"]
            else:
                obs_tensor = obs[next(iter(obs))]
        else:
            obs_tensor = obs
        
        obs_np = obs_tensor.detach().cpu().numpy().reshape(-1)
        
        # Publish current state to /localization_msg
        ros_node.publish_state(obs_np)
        
        # Publish camera image (if enabled)
        if args_cli.camera:
            try:
                if hasattr(unwrapped_env, "scene") and "tiled_camera" in unwrapped_env.scene.keys():
                    cam_data = unwrapped_env.scene["tiled_camera"].data.output["rgb"]
                    cam_np = cam_data.detach().cpu().numpy().squeeze()
                    ros_node.publish_camera(cam_np, frame_count)
            except Exception:
                pass

        # Internal gate planning or path-following (if enabled)
        gate_pos = None
        if path_points is not None:
            # Publish current waypoint from path_points[path_idx]
            if path_idx < len(path_points):
                target = path_points[path_idx]
                target_pos = np.array(target[0:3], dtype=np.float32)
                target_yaw = float(target[3])
                ros_node.publish_desired_pose(target_pos, target_yaw)
                # advance index when close
                pos = obs_np[0:3]
                dist = math.sqrt((pos[0]-target_pos[0])**2 + (pos[1]-target_pos[1])**2 + (pos[2]-target_pos[2])**2)
                if dist < path_reached_threshold:
                    if frame_count % 30 == 0:  # Log every 30 frames
                        print(f"[WAYPOINT] Publishing waypoint {path_idx}/{len(path_points)}: pos=({target_pos[0]:.2f}, {target_pos[1]:.2f}, {target_pos[2]:.2f}), yaw={target_yaw:.3f}")
                    path_idx += 1
            else:
                # finished path - publish last point (hold)
                last = path_points[-1]
                ros_node.publish_desired_pose(np.array(last[0:3], dtype=np.float32), float(last[3]))
                if frame_count % 60 == 0:
                    print(f"[WAYPOINT] Path completed! Holding at final waypoint: ({last[0]:.2f}, {last[1]:.2f}, {last[2]:.2f})")
        else:
            if not args_cli.external_planner:
                gate_pos, gate_yaw = get_gate_target_from_env(unwrapped_env)
                if gate_pos is not None:
                    ros_node.publish_desired_pose(gate_pos, gate_yaw)
        
        # Get RC commands from control node
        rc_channels, has_cmd = rc_buffer.get()
        
        if has_cmd:
            # Convert RC to motor actions
            actions_np = rc_channels_to_motor_actions(rc_channels, sim_cfg)
            # actions_np = rc_to_actions(rc_channels)
        else:
            # No command - hover (low throttle, neutral attitude)
            actions_np = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        
        # Get device from env
        device = unwrapped_env.device
        
        # Apply actions
        action_tensor = torch.from_numpy(actions_np).to(device).unsqueeze(0)
        
        with torch.inference_mode():
            obs, rew, terminated, truncated, info = env.step(action_tensor)
        
        frame_count += 1
        
        # Print status periodically
        if time.time() - last_status_time > status_interval:
            pos = obs_np[0:3]
            status = "RC Control" if has_cmd else "No RC (hovering)"
            gate_str = ""
            if not args_cli.external_planner and gate_pos is not None:
                gate_str = f" | Gate: ({gate_pos[0]:.1f}, {gate_pos[1]:.1f}, {gate_pos[2]:.1f})"
            print(f"[Frame {frame_count}] {status} | Pos: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}){gate_str}")
            last_status_time = time.time()
        
        # Real-time pacing
        elapsed = time.time() - start_time
        sleep_time = dt - elapsed
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)
        
        # Video recording exit
        if args_cli.video and frame_count >= args_cli.video_length:
            break
    
    # Cleanup
    env.close()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
    simulation_app.close()
