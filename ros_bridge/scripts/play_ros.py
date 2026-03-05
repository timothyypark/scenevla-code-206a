# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

import argparse

from isaaclab.app import AppLauncher


# add argparse arguments
parser = argparse.ArgumentParser(description="Run Isaac sim as a ROS bridge and wait for RC control input.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--save_cam", action="store_true", default=False, help="Save drone pov camera data")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--ml_framework",
    type=str,
    default="torch",
    choices=["torch", "jax", "jax-numpy"],
    help="Legacy arg kept for CLI compatibility (unused by bridge mode).",
)
parser.add_argument("--algorithm", type=str, default="PPO", choices=["AMP", "PPO", "IPPO", "MAPPO"], help="Legacy arg kept for CLI compatibility (unused by bridge mode).")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--renderer",
    type=str,
    default="RayTracedLighting",
    choices=["RayTracedLighting", "PathTracing"],
    help="Renderer to use.",
)
parser.add_argument("--log", type=int, default=None, help="Log the observations and metrics.")
parser.add_argument(
    "--rc_timeout",
    type=float,
    default=0.5,
    help="Seconds to keep last RC command before returning to hover.",
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras for ROS camera streaming and video recording
args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import time

import gymnasium as gym
import torch

# -------------------- ROS 2 / NumPy / msgs --------------------
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import Bool, Float32, Float32MultiArray
from geometry_msgs.msg import Pose, PoseStamped, Twist, TwistStamped, Vector3
from sensor_msgs.msg import Image as Ros_Image
from PIL import Image as PIL_Image
from cv_bridge import CvBridge  # Import the key library

try:
    from autonomy_msgs.msg import DroneState
except ImportError:
    DroneState = None

try:
    from mavros_msgs.msg import OverrideRCIn
except ImportError:
    OverrideRCIn = None
# Initialize the CvBridge object
bridge = CvBridge()

# ==================== OBSERVATION LAYOUT (edit to match your task) ====================
# Whiteboard flow: a 16-len tensor from env -> ROS
# Env cfg defines: position(3), attitude/quat(4), lin_vel(3), ang_vel(3), target_pos_b(3)
#   0:3   -> position [px,py,pz]
#   3:7   -> quaternion [w,x,y,z]
#   7:10  -> linear velocity [vx,vy,vz]
#   10:13 -> angular velocity [wx,wy,wz]
#   13:16 -> body-frame goal delta [dx_b,dy_b,dz_b]
OBS_MAP = {
    "pos":   (0, 3),
    "quat":  (3, 7),
    "lin_v": (7, 10),
    "ang_v": (10, 13),
    "goal_b":(13, 16),
}
assert sum((e - s) for s, e in OBS_MAP.values()) == 16, "OBS_MAP slices must total 16 elements."

# ==================== RC→ACTION MIXING (edit signs/gains to match your props/axes) ====================
# RC input ordering: [roll, pitch, thrust, yaw_rate]
# Action/motor order (matches Isaac allocation matrix column order):
#   actions[0] = front-left  (FL) — CW,  at (+X,+Y)
#   actions[1] = front-right (FR) — CCW, at (+X,-Y)
#   actions[2] = rear-right  (RR) — CW,  at (-X,-Y)
#   actions[3] = rear-left   (RL) — CCW, at (-X,+Y)
#
# Allocation matrix A maps [roll, pitch, thrust, yaw] -> [FL, FR, RR, RL]
A_DEFAULT = np.array([
    #   roll   pitch  thrust  yaw
    [  +1.0,  +1.0,   1.0,   +1.0],  # FL
    [  -1.0,  +1.0,   1.0,   -1.0],  # FR
    [  -1.0,  -1.0,   1.0,   +1.0],  # RR
    [  +1.0,  -1.0,   1.0,   -1.0],  # RL
], dtype=np.float32)

# Per-channel RC gains: attitude scaled to 50% to leave headroom for throttle
RC_GAINS = np.array([0.5, 0.5, 1.0, 0.5], dtype=np.float32)


def _airmode_mix(mix, u_roll, u_pitch, u_throttle, u_yaw):
    """Betaflight-style airmode mixer: shift throttle to preserve attitude differential."""
    u_all = np.array([u_roll, u_pitch, u_throttle, u_yaw], dtype=np.float64)
    motors = mix @ u_all

    att_only = mix @ np.array([u_roll, u_pitch, 0.0, u_yaw], dtype=np.float64)
    att_range = np.max(att_only) - np.min(att_only)
    if att_range > 2.0:
        att_only *= (2.0 / att_range)
        thr_only = mix @ np.array([0.0, 0.0, u_throttle, 0.0], dtype=np.float64)
        motors = thr_only + att_only

    m_max = np.max(motors)
    if m_max > 1.0:
        motors -= (m_max - 1.0)
    if np.min(motors) < -1.0:
        motors -= (np.min(motors) + 1.0)

    return np.clip(motors, -1.0, 1.0).astype(np.float32)


def rc_to_actions(rc_vec, A=A_DEFAULT, rc_gains=RC_GAINS,
                  a_min=-1.0, a_max=1.0):
    """
    rc_vec: [roll, pitch, thrust, yaw_rate]
    returns actions: [FL, FR, RR, RL] with Betaflight-style airmode mixing.
    """
    u = rc_vec * rc_gains
    return _airmode_mix(A.astype(np.float64), float(u[0]), float(u[1]),
                        float(u[2]), float(u[3]))

# -------------------- Simple buffer for latest RC command --------------------
class RCBuffer:
    def __init__(self, timeout_sec: float = 0.5):
        self._rc = np.zeros(4, dtype=np.float32)
        self._has_cmd = False
        self._last_update = 0.0
        self._timeout_sec = float(timeout_sec)

    def update(self, arr):
        if arr is None or len(arr) < 4:
            return
        self._rc = np.array(arr[:4], dtype=np.float32)
        self._has_cmd = True
        self._last_update = time.monotonic()

    def update_from_pwm(self, channels):
        """Betaflight-linear: all channels use (PWM - 1500) / 500. Mid-stick = hover."""
        if channels is None or len(channels) < 4:
            return
        roll = np.clip((float(channels[0]) - 1500.0) / 500.0, -1.0, 1.0)
        pitch = np.clip((float(channels[1]) - 1500.0) / 500.0, -1.0, 1.0)
        throttle = np.clip((float(channels[2]) - 1500.0) / 500.0, -1.0, 1.0)
        yaw = np.clip((float(channels[3]) - 1500.0) / 500.0, -1.0, 1.0)
        self.update([roll, pitch, throttle, yaw])

    def get(self):
        if not self._has_cmd:
            return self._rc.copy(), False
        fresh = (time.monotonic() - self._last_update) <= self._timeout_sec
        return self._rc.copy(), fresh

# -------------------- ROS 2 node that bridges state pub + RC sub --------------------
class IsaacRosBridge(Node):
    def __init__(self, rc_buffer: RCBuffer, motor_actions_timeout_sec: float = 0.5):
        super().__init__("isaac_ros_bridge")
        self.rc_buffer = rc_buffer
        self._motor_actions_timeout = motor_actions_timeout_sec
        self._motor_actions = None
        self._motor_actions_time = 0.0

        # State publishers (legacy topics)
        self.state_pose_pub = self.create_publisher(Pose, "/drone/state/pose", 10)
        self.state_twist_pub = self.create_publisher(Twist, "/drone/state/twist", 10)
        self.state_goal_pub = self.create_publisher(Vector3, "/drone/state/goal_b", 10)
        self.state_raw_pub = self.create_publisher(Float32MultiArray, "/drone/state/raw", 10)

        # Rich telemetry topics
        self.state_obs_full_pub = self.create_publisher(Float32MultiArray, "/drone/state/obs_full", 10)
        self.state_actions_pub = self.create_publisher(Float32MultiArray, "/drone/state/actions_cmd", 10)
        self.state_reward_pub = self.create_publisher(Float32, "/drone/state/reward", 10)
        self.state_done_pub = self.create_publisher(Bool, "/drone/state/done", 10)
        self.state_rc_active_pub = self.create_publisher(Bool, "/drone/state/rc_active", 10)
        self.scene_target_pose_pub = self.create_publisher(PoseStamped, "/drone/scene/target_pose", 10)
        self.scene_target_raw_pub = self.create_publisher(Float32MultiArray, "/drone/scene/target_raw", 10)

        # Optional flightstack-compatible fused state topic
        self.flightstack_state_pub = None
        if DroneState is not None:
            self.flightstack_state_pub = self.create_publisher(DroneState, "/localization_msg", 10)

        self.image_pub = self.create_publisher(Ros_Image, "/camera/image_raw", 1)

        # RC override input(s):
        # - preferred: main_flightstack mavros OverrideRCIn on /rc/override
        # - legacy: Float32MultiArray on /rc/override_legacy
        self.rc_sub = None
        self.rc_pwm_sub = None
        if OverrideRCIn is not None:
            self.rc_pwm_sub = self.create_subscription(
                OverrideRCIn, "/rc/override", self._on_rc_pwm, 10
            )
            self.rc_sub = self.create_subscription(
                Float32MultiArray, "/rc/override_legacy", self._on_rc, 10
            )
        else:
            self.rc_sub = self.create_subscription(
                Float32MultiArray, "/rc/override", self._on_rc, 10
            )
        self.create_subscription(
            Float32MultiArray, "/rc/motor_actions", self._on_motor_actions, 10
        )

    def _on_rc(self, msg: Float32MultiArray):
        self.rc_buffer.update(msg.data)

    def _on_rc_pwm(self, msg):
        self.rc_buffer.update_from_pwm(msg.channels)

    def _on_motor_actions(self, msg: Float32MultiArray):
        if msg.data is not None and len(msg.data) >= 4:
            self._motor_actions = np.array(msg.data[:4], dtype=np.float32)
            self._motor_actions_time = time.monotonic()

    def get_motor_actions_if_fresh(self):
        """Return 4-D motor actions if /rc/motor_actions was received recently; else None."""
        if self._motor_actions is None:
            return None
        if (time.monotonic() - self._motor_actions_time) > self._motor_actions_timeout:
            return None
        return self._motor_actions.copy()

    def publish_cam(self, img: np.ndarray, frame_id: int):
        img_uint8 = img.astype(np.uint8)

        # Convert NumPy array to ROS Image message
        try:
            ros_image_msg = bridge.cv2_to_imgmsg(img_uint8, encoding="rgb8")
        except Exception:
            return

        ros_image_msg.header.stamp = self.get_clock().now().to_msg()
        ros_image_msg.header.frame_id = f"camera_{frame_id}"
        self.image_pub.publish(ros_image_msg)

    def publish_state(self, obs_np: np.ndarray, obs_full_np: np.ndarray | None = None):
        # Raw obs (len=16) + full observation payload when available
        self.state_raw_pub.publish(Float32MultiArray(data=obs_np.astype(np.float32).tolist()))
        if obs_full_np is not None:
            self.state_obs_full_pub.publish(Float32MultiArray(data=obs_full_np.astype(np.float32).tolist()))

        # Structured messages
        s, e = OBS_MAP["quat"]; quat = obs_np[s:e]
        s, e = OBS_MAP["pos"]; pos = obs_np[s:e]
        s, e = OBS_MAP["lin_v"]; linv = obs_np[s:e]
        s, e = OBS_MAP["ang_v"]; angv = obs_np[s:e]
        s, e = OBS_MAP["goal_b"]; goal = obs_np[s:e]

        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = float(pos[0]), float(pos[1]), float(pos[2])
        pose.orientation.w = float(quat[0])
        pose.orientation.x = float(quat[1])
        pose.orientation.y = float(quat[2])
        pose.orientation.z = float(quat[3])
        self.state_pose_pub.publish(pose)

        twist = Twist()
        twist.linear.x, twist.linear.y, twist.linear.z = float(linv[0]), float(linv[1]), float(linv[2])
        twist.angular.x, twist.angular.y, twist.angular.z = float(angv[0]), float(angv[1]), float(angv[2])
        self.state_twist_pub.publish(twist)

        goal_b = Vector3()
        goal_b.x, goal_b.y, goal_b.z = float(goal[0]), float(goal[1]), float(goal[2])
        self.state_goal_pub.publish(goal_b)

        if self.flightstack_state_pub is not None:
            stamp = self.get_clock().now().to_msg()
            ds = DroneState()
            ds.header.stamp = stamp
            ds.header.frame_id = "map"

            ds.pose = PoseStamped()
            ds.pose.header.stamp = stamp
            ds.pose.header.frame_id = "map"
            ds.pose.pose = pose

            ds.twist = TwistStamped()
            ds.twist.header.stamp = stamp
            ds.twist.header.frame_id = "base_link"
            ds.twist.twist = twist

            self.flightstack_state_pub.publish(ds)

    def publish_scene_target(self, target_pose: np.ndarray | None):
        if target_pose is None or len(target_pose) < 7:
            return
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.pose.position.x = float(target_pose[0])
        msg.pose.position.y = float(target_pose[1])
        msg.pose.position.z = float(target_pose[2])
        msg.pose.orientation.w = float(target_pose[3])
        msg.pose.orientation.x = float(target_pose[4])
        msg.pose.orientation.y = float(target_pose[5])
        msg.pose.orientation.z = float(target_pose[6])
        self.scene_target_pose_pub.publish(msg)
        self.scene_target_raw_pub.publish(Float32MultiArray(data=np.asarray(target_pose, dtype=np.float32).tolist()))

    def publish_step_metrics(self, actions_np: np.ndarray, reward_value: float, done: bool, rc_active: bool):
        self.state_actions_pub.publish(Float32MultiArray(data=actions_np.astype(np.float32).tolist()))
        self.state_reward_pub.publish(Float32(data=float(reward_value)))
        self.state_done_pub.publish(Bool(data=bool(done)))
        self.state_rc_active_pub.publish(Bool(data=bool(rc_active)))

# ----------------------------------------------------------------------

import isaaclab_tasks  # noqa: F401

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict
from isaaclab_tasks.utils import parse_env_cfg

import tasks  # noqa: F401
from utils.logger import CSVLogger

def _get_target_pose_from_env(env):
    """Get target command pose as [x, y, z, qw, qx, qy, qz] if available."""
    try:
        if hasattr(env, "command_manager"):
            cmd_term = env.command_manager.get_term("target")
            if cmd_term is not None:
                return cmd_term.command[0].detach().cpu().numpy()
    except Exception:
        return None
    return None


def main():
    """Run Isaac sim as a ROS interface bridge waiting for external autonomy."""
    if args_cli.log and args_cli.num_envs and args_cli.num_envs > 1:
        raise ValueError("Logging is only supported for a single agent. Set --num_envs to 1.")

    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    log_dir = os.path.abspath(os.path.join("logs", "play_ros", args_cli.task or "default"))
    
    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance for consistent stepping
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # get environment (step) dt for real-time evaluation
    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt

    if args_cli.log:
        logger = CSVLogger(log_dir)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # -------------------- ROS 2 init + bridge --------------------
    rclpy.init(args=None)
    rc_buffer = RCBuffer(timeout_sec=args_cli.rc_timeout)
    ros_node = IsaacRosBridge(rc_buffer)
    executor = SingleThreadedExecutor()
    executor.add_node(ros_node)

    # reset environment
    obs, _ = env.reset()
    timestep = 0
    num_episode = 0

    # saving camera_output locally
    camera_out_dir = f"camerapov/{args_cli.task}"
    if args_cli.save_cam:
        os.makedirs(camera_out_dir, exist_ok=True)

    print("\n" + "=" * 64)
    print("Isaac ROS Bridge (External Autonomy Interface)")
    print("=" * 64)
    print("Subscribing (input):")
    print("  /rc/motor_actions      (Float32MultiArray) [highest priority, from PD/thrust_mapping]")
    if OverrideRCIn is not None:
        print("  /rc/override           (mavros_msgs/OverrideRCIn) [RC PWM fallback]")
        print("  /rc/override_legacy    (std_msgs/Float32MultiArray) [optional]")
    else:
        print("  /rc/override           (std_msgs/Float32MultiArray)")
    print("Publishing (telemetry):")
    print("  /drone/state/{pose,twist,goal_b,raw,obs_full,actions_cmd,reward,done,rc_active}")
    print("  /drone/scene/{target_pose,target_raw}")
    print("  /camera/image_raw")
    if DroneState is not None:
        print("  /localization_msg      (autonomy_msgs/DroneState)")
    print(f"RC timeout fallback to hover: {args_cli.rc_timeout:.2f}s")
    print("=" * 64 + "\n")

    # simulate environment
    frame_count = 0
    while simulation_app.is_running():
        start_time = time.time()

        # Allow ROS callbacks (RC updates) to run
        executor.spin_once(timeout_sec=0.0)

        # --- Publish state to ROS ---
        # Convert obs to a flat numpy vector (len=16) for publishing
        if isinstance(obs, dict):
            # multi-agent dict -> take first agent's obs for publishing (adjust as needed)
            first_key = next(iter(obs))
            obs_tensor = obs[first_key]
        else:
            obs_tensor = obs

        # Ensure we have a 1D tensor (B=1) -> (16,)
        obs_np = obs_tensor.detach().cpu().numpy().reshape(-1)
        # Safety: only publish the first 16 entries even if wrapper adds extras
        if obs_np.shape[0] < 16:
            # pad if needed (unlikely in your setup)
            obs_np = np.pad(obs_np, (0, 16 - obs_np.shape[0]), mode="constant")
        else:
            obs_np = obs_np[:16]
        ros_node.publish_state(obs_np, obs_full_np=obs_tensor.detach().cpu().numpy().reshape(-1))
        ros_node.publish_scene_target(_get_target_pose_from_env(env.unwrapped))

        # --- Build actions ---
        # Priority: /rc/motor_actions (direct from PD/thrust_mapping) > RC PWM override > hover
        actions_from_mapping = ros_node.get_motor_actions_if_fresh()
        if actions_from_mapping is not None:
            actions_np = actions_from_mapping
            has_cmd = True
        else:
            rc_vec, has_cmd = rc_buffer.get()
            if has_cmd:
                actions_np = rc_to_actions(rc_vec)
            else:
                actions_np = np.zeros(4, dtype=np.float32)

        action_tensor = torch.from_numpy(actions_np).to(obs_tensor.device).unsqueeze(0)
        actions = action_tensor
        if hasattr(env, "possible_agents"):
            actions = {a: action_tensor for a in env.possible_agents}

        # --- Step env ---
        with torch.inference_mode():
            obs, rew, terminated, truncated, info = env.step(actions)

        rew_value = float(rew.mean().item()) if hasattr(rew, "mean") else float(rew)
        term = (terminated is True) or (hasattr(terminated, "any") and terminated.any())
        trunc = (truncated is True) or (hasattr(truncated, "any") and truncated.any())
        ros_node.publish_step_metrics(actions_np=actions_np, reward_value=rew_value, done=(term or trunc), rc_active=has_cmd)

        # --- Camera data (only if tiled_camera exists in the scene) ---
        unwrapped_env = env.unwrapped
        if hasattr(unwrapped_env, "scene") and "tiled_camera" in unwrapped_env.scene.keys():
            camera_data = unwrapped_env.scene["tiled_camera"].data.output["rgb"].detach().cpu().numpy().squeeze()
            if args_cli.save_cam:
                frame_filename = os.path.join(
                            camera_out_dir, 
                            f"frame_{frame_count}.png"
                        )
                PIL_Image.fromarray(camera_data).save(frame_filename)
            ros_node.publish_cam(camera_data, frame_count)
        frame_count += 1

        if args_cli.video:
            timestep += 1
            # exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

        if args_cli.log:
            # Handle bool or vectorized done flags
            if term or trunc:
                num_episode += 1
                logger.save()
                if num_episode >= args_cli.log:
                    break
            if isinstance(info, dict) and "metrics" in info:
                logger.log(info["metrics"])

    # close the simulator
    env.close()
    ros_node.destroy_node()

    # shutdown ROS 2
    rclpy.shutdown()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
