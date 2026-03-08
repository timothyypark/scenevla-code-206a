"""Isaac Sim <-> ROS bridge node for external autonomy stacks.

This node:
- launches Isaac Lab task simulation,
- ingests RC override commands,
- keeps hovering when RC is missing/stale,
- publishes rich telemetry (state, raw obs, camera, scene target, step metrics).

Import order matters: isaaclab modules that depend on Omniverse Kit (isaaclab.envs,
isaaclab_tasks, tasks) must be imported AFTER AppLauncher starts.  Only isaaclab.app
is safe to import at module level.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import threading
import time

from isaaclab.app import AppLauncher

# ═══════════════════════════════════════════════════════════════════════════
# Startup UX: GPU check, progress spinner, shader-compilation monitor
# ═══════════════════════════════════════════════════════════════════════════

_BOLD = "\033[1m"
_DIM = "\033[2m"
_GREEN = "\033[92m"
_YELLOW = "\033[93m"
_RED = "\033[91m"
_CYAN = "\033[96m"
_RESET = "\033[0m"
_CLEAR_LINE = "\r\033[K"
_SPINNER = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]


def _check_gpu():
    """Validate that an NVIDIA GPU + CUDA driver is available before launching."""
    print(f"\n{_BOLD}{'=' * 72}{_RESET}")
    print(f"{_BOLD}  Isaac Drone Racer — ROS Bridge{_RESET}")
    print(f"{'=' * 72}\n")

    nvsmi = shutil.which("nvidia-smi")
    if nvsmi is None:
        print(f"  {_RED}[ERROR]{_RESET} nvidia-smi not found. Is the NVIDIA driver installed?")
        sys.exit(1)

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        lines = [l.strip() for l in result.stdout.strip().splitlines() if l.strip()]
        if not lines:
            raise RuntimeError("nvidia-smi returned no GPU info")

        print(f"  {_GREEN}[GPU]{_RESET}  Detected GPUs:")
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            idx, name = parts[0], parts[1]
            mem = parts[2] if len(parts) > 2 else "?"
            drv = parts[3] if len(parts) > 3 else "?"
            rtx = "RTX" in name.upper()
            tag = f"{_GREEN}OK{_RESET}" if rtx else f"{_YELLOW}non-RTX (will be skipped){_RESET}"
            print(f"         GPU {idx}: {name}  ({mem} MB, driver {drv})  [{tag}]")

        cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES", None)
        if cuda_env is not None:
            print(f"  {_YELLOW}[WARN]{_RESET} CUDA_VISIBLE_DEVICES={cuda_env}")
            print(f"         Isaac Sim may remap GPU indices. Unset if you see device errors.")
        print()

    except Exception as e:
        print(f"  {_YELLOW}[WARN]{_RESET} Could not query GPU info: {e}\n")


def _find_kit_log():
    """Find the most recent Kit log file written during this session."""
    patterns = [
        os.path.expanduser("~/.nvidia-omniverse/logs/Kit/Isaac-Sim*/4.5/*.log"),
        os.path.join(sys.prefix, "lib/python*/site-packages/omni/logs/Kit/Isaac-Sim/4.5/*.log"),
    ]
    candidates = []
    for pat in patterns:
        candidates.extend(glob.glob(pat))
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


class _StartupMonitor:
    """Background thread that tails the Kit log and shows progress to the user."""

    def __init__(self):
        self._stop = threading.Event()
        self._phase = "Launching Isaac Sim..."
        self._shader_secs = 0
        self._thread = None
        self._start_time = time.monotonic()

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self, final_msg: str = ""):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        sys.stderr.write(f"{_CLEAR_LINE}")
        if final_msg:
            print(final_msg)

    def set_phase(self, phase: str):
        self._phase = phase

    def _run(self):
        tick = 0
        first_shader_warned = False
        log_path = None

        while not self._stop.is_set():
            elapsed = int(time.monotonic() - self._start_time)
            spin = _SPINNER[tick % len(_SPINNER)]
            mins, secs = divmod(elapsed, 60)
            ts = f"{mins}:{secs:02d}"

            if log_path is None:
                log_path = _find_kit_log()

            if log_path and os.path.isfile(log_path):
                try:
                    with open(log_path, "r", errors="replace") as f:
                        f.seek(max(0, os.path.getsize(log_path) - 8192))
                        tail = f.read()

                    if "Waiting for RtPso async group" in tail:
                        for line in reversed(tail.splitlines()):
                            if "RtPso async group" in line and "seconds so far" in line:
                                try:
                                    self._shader_secs = int(line.split("compilation:")[1].split("seconds")[0].strip())
                                except (IndexError, ValueError):
                                    pass
                                break

                        self._phase = (
                            f"Compiling RT shaders ({self._shader_secs}s)"
                        )
                        if not first_shader_warned:
                            sys.stderr.write(f"{_CLEAR_LINE}")
                            print(
                                f"\n  {_YELLOW}[INFO]{_RESET} First-time Ray Tracing Pipeline State Object (RtPso) shader\n"
                                f"         compilation in progress. This is normal and only happens once —\n"
                                f"         compiled shaders are cached for future launches.\n"
                                f"         This can take 3-7 minutes on first run.\n"
                            )
                            first_shader_warned = True

                    elif "app ready" in tail.lower():
                        self._phase = "Kit ready, loading environment..."
                except Exception:
                    pass

            sys.stderr.write(
                f"{_CLEAR_LINE}  {_CYAN}{spin}{_RESET}  [{ts}] {_DIM}{self._phase}{_RESET}"
            )
            sys.stderr.flush()

            self._stop.wait(0.25)
            tick += 1


# ---------------------------------------------------------------------------
# CLI parsing + AppLauncher must happen at module level (before Kit-dependent
# imports).  play_ros.py and play_flightstack.py use the same pattern.
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Run Isaac sim as ROS bridge and wait for RC input.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos.")
parser.add_argument("--video_length", type=int, default=200, help="Video length in steps.")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments.")
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-Drone-Racer-A2RL-full-Play-v5",
    help="Isaac Lab task ID (default: Isaac-Drone-Racer-A2RL-full-Play-v5).",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time.")
parser.add_argument(
    "--renderer",
    type=str,
    default="RayTracedLighting",
    choices=["RayTracedLighting", "PathTracing"],
    help="Renderer to use.",
)
parser.add_argument("--save_cam", action="store_true", default=False, help="Save local camera frames.")
parser.add_argument("--log", type=int, default=None, help="Save CSV logs after episodes.")
parser.add_argument("--rc_timeout", type=float, default=0.5, help="RC stale timeout in seconds.")
parser.add_argument(
    "--go_delay_sec",
    type=float,
    default=2.0,
    help="Seconds after sim start before publishing /sim/go (True).",
)
parser.add_argument(
    "--bridge-mode",
    action="store_true",
    default=False,
    help="When set, skip /localization_msg (bridge_node in isaac_sim_bridge handles it).",
)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

_check_gpu()
_monitor = _StartupMonitor()
_monitor.start()

print(f"  {_DIM}Task:     {args_cli.task}{_RESET}")
print(f"  {_DIM}Envs:     {args_cli.num_envs or 1}{_RESET}")
print(f"  {_DIM}Renderer: {args_cli.renderer}{_RESET}")
print(f"  {_DIM}Device:   {getattr(args_cli, 'device', 'cuda:0')}{_RESET}")
bridge_str = "ON (bridge_node handles /localization_msg)" if getattr(args_cli, "bridge_mode", False) else "OFF (standalone)"
print(f"  {_DIM}Bridge:   {bridge_str}{_RESET}")
print()

_monitor.set_phase("Starting Omniverse Kit + Isaac Sim...")
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
_monitor.set_phase("Kit started, importing environment modules...")

# ---------------------------------------------------------------------------
# Kit is running.  Now safe to import everything that touches Omniverse.
# ---------------------------------------------------------------------------

import gymnasium as gym
import numpy as np
import torch
from PIL import Image as PIL_Image

import isaaclab_tasks  # noqa: F401 – registers gymnasium envs
import rclpy
import tasks  # noqa: F401 – registers project-local envs
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseStamped, Twist, TwistStamped, Vector3
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab_tasks.utils import parse_env_cfg
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import Bool, Float32, Float32MultiArray
from utils.logger import CSVLogger

try:
    from idr_autonomy_msgs.msg import DroneState
except ImportError:
    try:
        from autonomy_msgs.msg import DroneState
    except ImportError:
        DroneState = None

try:
    from mavros_msgs.msg import OverrideRCIn
except ImportError:
    OverrideRCIn = None


OBS_MAP = {
    "pos": (0, 3),
    "quat": (3, 7),
    "lin_v": (7, 10),
    "ang_v": (10, 13),
    "goal_b": (13, 16),
}
assert sum((e - s) for s, e in OBS_MAP.values()) == 16

A_DEFAULT = np.array(
    [
        [+1.0, +1.0, 1.0, +1.0],  # FL (Isaac action[0])
        [-1.0, +1.0, 1.0, -1.0],  # FR (Isaac action[1])
        [-1.0, -1.0, 1.0, +1.0],  # RR (Isaac action[2])
        [+1.0, -1.0, 1.0, -1.0],  # RL (Isaac action[3])
    ],
    dtype=np.float32,
)
RC_GAINS = np.array([0.5, 0.5, 1.0, 0.5], dtype=np.float32)


def _airmode_mix(mix: np.ndarray, u_roll: float, u_pitch: float,
                 u_throttle: float, u_yaw: float) -> np.ndarray:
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


def rc_to_actions(
    rc_vec: np.ndarray,
    a: np.ndarray = A_DEFAULT,
    rc_gains: np.ndarray = RC_GAINS,
    action_min: float = -1.0,
    action_max: float = 1.0,
) -> np.ndarray:
    u = rc_vec * rc_gains
    return _airmode_mix(a.astype(np.float64), float(u[0]), float(u[1]),
                        float(u[2]), float(u[3]))


class RCBuffer:
    """Stores latest RC input with timeout freshness."""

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


class IsaacRosBridge(Node):
    def __init__(self, rc_buffer: RCBuffer, motor_actions_timeout_sec: float = 0.5,
                 publish_localization: bool = True):
        super().__init__("isaac_ros_bridge")
        self._bridge = CvBridge()
        self.rc_buffer = rc_buffer
        self._motor_actions_timeout = motor_actions_timeout_sec
        self._motor_actions = None
        self._motor_actions_time = 0.0

        self.state_pose_pub = self.create_publisher(Pose, "/drone/state/pose", 10)
        self.state_twist_pub = self.create_publisher(Twist, "/drone/state/twist", 10)
        self.state_goal_pub = self.create_publisher(Vector3, "/drone/state/goal_b", 10)
        self.state_raw_pub = self.create_publisher(Float32MultiArray, "/drone/state/raw", 10)

        self.state_obs_full_pub = self.create_publisher(Float32MultiArray, "/drone/state/obs_full", 10)
        self.state_actions_pub = self.create_publisher(Float32MultiArray, "/drone/state/actions_cmd", 10)
        self.state_reward_pub = self.create_publisher(Float32, "/drone/state/reward", 10)
        self.state_done_pub = self.create_publisher(Bool, "/drone/state/done", 10)
        self.state_rc_active_pub = self.create_publisher(Bool, "/drone/state/rc_active", 10)
        self.scene_target_pose_pub = self.create_publisher(PoseStamped, "/drone/scene/target_pose", 10)
        self.scene_target_raw_pub = self.create_publisher(Float32MultiArray, "/drone/scene/target_raw", 10)
        self.image_pub = self.create_publisher(RosImage, "/camera/image_raw", 1)

        self.flightstack_state_pub = None
        if publish_localization and DroneState is not None:
            self.flightstack_state_pub = self.create_publisher(DroneState, "/localization_msg", 10)

        self.sim_go_pub = self.create_publisher(Bool, "/sim/go", 10)
        self._reset_requested = False
        self.create_subscription(Bool, "/sim/reset", self._on_reset, 10)

        if OverrideRCIn is not None:
            self.create_subscription(OverrideRCIn, "/rc/override", self._on_rc_pwm, 10)
            self.create_subscription(OverrideRCIn, "rc/cmd_pwm", self._on_rc_pwm, 10)
            self.create_subscription(Float32MultiArray, "/rc/override_legacy", self._on_rc, 10)
        else:
            self.create_subscription(Float32MultiArray, "/rc/override", self._on_rc, 10)
        self.create_subscription(Float32MultiArray, "/rc/motor_actions", self._on_motor_actions, 10)

    def _on_rc(self, msg: Float32MultiArray):
        self.rc_buffer.update(msg.data)

    def _on_rc_pwm(self, msg):
        self.rc_buffer.update_from_pwm(msg.channels)

    def _on_reset(self, msg: Bool):
        if msg.data:
            self._reset_requested = True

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
        try:
            ros_msg = self._bridge.cv2_to_imgmsg(img.astype(np.uint8), encoding="rgb8")
        except Exception:
            return
        ros_msg.header.stamp = self.get_clock().now().to_msg()
        ros_msg.header.frame_id = f"camera_{frame_id}"
        self.image_pub.publish(ros_msg)

    def publish_state(self, obs_np: np.ndarray, obs_full_np: np.ndarray | None = None):
        self.state_raw_pub.publish(Float32MultiArray(data=obs_np.astype(np.float32).tolist()))
        if obs_full_np is not None:
            self.state_obs_full_pub.publish(Float32MultiArray(data=obs_full_np.astype(np.float32).tolist()))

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


def _get_target_pose_from_env(env):
    try:
        if hasattr(env, "command_manager"):
            cmd_term = env.command_manager.get_term("target")
            if cmd_term is not None:
                return cmd_term.command[0].detach().cpu().numpy()
    except Exception:
        return None
    return None


def main():
    global _monitor

    if args_cli.log and args_cli.num_envs and args_cli.num_envs > 1:
        raise ValueError("Logging is only supported for a single agent. Set --num_envs to 1.")

    _monitor.set_phase("Parsing environment config...")
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    log_dir = os.path.abspath(os.path.join("logs", "ros_bridge", args_cli.task or "default"))

    _monitor.set_phase(f"Creating environment: {args_cli.task}...")
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt

    if args_cli.log:
        logger = CSVLogger(log_dir)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    _monitor.set_phase("Initializing ROS 2 bridge node...")
    rclpy.init(args=None)
    rc_buffer = RCBuffer(timeout_sec=args_cli.rc_timeout)
    publish_loc = not getattr(args_cli, "bridge_mode", False)
    ros_node = IsaacRosBridge(rc_buffer, publish_localization=publish_loc)
    executor = SingleThreadedExecutor()
    executor.add_node(ros_node)

    _monitor.set_phase("Resetting environment (first physics step)...")
    obs, _ = env.reset()

    # Debug: print raw observation right after reset
    _obs_t = obs[next(iter(obs))] if isinstance(obs, dict) else obs
    _obs_flat = _obs_t.detach().cpu().numpy().reshape(-1)
    print(f"  [DEBUG] obs after reset (first 20): {_obs_flat[:20]}", flush=True)
    # Also check actual root state from the env
    _uw = env.unwrapped
    if hasattr(_uw, "scene") and "robot" in _uw.scene.keys():
        _rpos = _uw.scene["robot"].data.root_pos_w.detach().cpu().numpy()
        print(f"  [DEBUG] robot root_pos_w: {_rpos}", flush=True)
        _origins = _uw.scene.env_origins.detach().cpu().numpy()
        print(f"  [DEBUG] env_origins: {_origins}", flush=True)

    # Warm-up: step a few times with zero actions so the reset writes propagate
    _monitor.set_phase("Warm-up steps (settling physics after reset)...")
    _obs_dev = _obs_t.device
    zero_act = torch.full((1, 4), -1.0, device=_obs_dev)
    if hasattr(env, "possible_agents"):
        warm_act = {a: zero_act for a in env.possible_agents}
    else:
        warm_act = zero_act
    for _ in range(10):
        with torch.inference_mode():
            obs, _, _, _, _ = env.step(warm_act)

    _obs_t = obs[next(iter(obs))] if isinstance(obs, dict) else obs
    _obs_flat = _obs_t.detach().cpu().numpy().reshape(-1)
    print(f"  [DEBUG] obs after warm-up (first 20): {_obs_flat[:20]}", flush=True)
    if hasattr(_uw, "scene") and "robot" in _uw.scene.keys():
        _rpos = _uw.scene["robot"].data.root_pos_w.detach().cpu().numpy()
        print(f"  [DEBUG] robot root_pos_w after warm-up: {_rpos}", flush=True)

    startup_elapsed = time.monotonic() - _monitor._start_time
    _monitor.stop(
        f"\n  {_GREEN}[READY]{_RESET} Isaac Sim bridge is live!  "
        f"(startup took {startup_elapsed:.0f}s)\n"
        f"  {_DIM}Publishing: /drone/state/pose, /drone/state/twist, /camera/image_raw{_RESET}\n"
        f"  {_DIM}Subscribing: /rc/motor_actions, rc/cmd_pwm, /rc/override{_RESET}\n"
        f"  {_DIM}GO signal will publish to /sim/go after {args_cli.go_delay_sec}s{_RESET}\n"
        f"{'=' * 72}\n"
    )
    timestep = 0
    num_episode = 0
    frame_count = 0
    go_published = False
    got_first_cmd = False

    camera_out_dir = f"camerapov/{args_cli.task}"
    if args_cli.save_cam:
        os.makedirs(camera_out_dir, exist_ok=True)

    # Publish initial state and wait for first /rc/motor_actions before stepping.
    print(f"  {_DIM}Waiting for first /rc/motor_actions before stepping sim...{_RESET}", flush=True)
    while simulation_app.is_running():
        executor.spin_once(timeout_sec=0.01)
        if isinstance(obs, dict):
            obs_tensor = obs[next(iter(obs))]
        else:
            obs_tensor = obs
        obs_full = obs_tensor.detach().cpu().numpy().reshape(-1)
        obs_np = obs_full[:16] if obs_full.shape[0] >= 16 else np.pad(obs_full, (0, 16 - obs_full.shape[0]))
        ros_node.publish_state(obs_np, obs_full_np=obs_full)
        fresh = ros_node.get_motor_actions_if_fresh()
        if fresh is not None:
            got_first_cmd = True
            break

    sim_start_time = time.monotonic()
    print(f"  {_GREEN}[GO]{_RESET} First command received, starting sim loop.")

    while simulation_app.is_running():
        start_time = time.time()
        executor.spin_once(timeout_sec=0.0)

        # Respawn: reset env and warm-up without relaunching Isaac
        if getattr(ros_node, "_reset_requested", False):
            ros_node._reset_requested = False
            with torch.inference_mode():
                obs, _ = env.reset()
            _obs_t = obs[next(iter(obs))] if isinstance(obs, dict) else obs
            _obs_dev = _obs_t.device
            zero_act = torch.full((1, 4), -1.0, device=_obs_dev)
            warm_act = {a: zero_act for a in env.possible_agents} if hasattr(env, "possible_agents") else zero_act
            for _ in range(10):
                with torch.inference_mode():
                    obs, _, _, _, _ = env.step(warm_act)
            print(f"  {_GREEN}[RESPAWN]{_RESET} Drone reset to start position.", flush=True)
            continue

        if isinstance(obs, dict):
            obs_tensor = obs[next(iter(obs))]
        else:
            obs_tensor = obs

        obs_full = obs_tensor.detach().cpu().numpy().reshape(-1)
        obs_np = obs_full[:16] if obs_full.shape[0] >= 16 else np.pad(obs_full, (0, 16 - obs_full.shape[0]))
        ros_node.publish_state(obs_np, obs_full_np=obs_full)
        ros_node.publish_scene_target(_get_target_pose_from_env(env.unwrapped))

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

        with torch.inference_mode():
            obs, rew, terminated, truncated, info = env.step(actions)

        rew_value = float(rew.mean().item()) if hasattr(rew, "mean") else float(rew)
        term = (terminated is True) or (hasattr(terminated, "any") and terminated.any())
        trunc = (truncated is True) or (hasattr(truncated, "any") and truncated.any())
        ros_node.publish_step_metrics(actions_np=actions_np, reward_value=rew_value, done=(term or trunc), rc_active=has_cmd)

        go_elapsed = time.monotonic() - sim_start_time
        if go_elapsed >= args_cli.go_delay_sec and go_elapsed < args_cli.go_delay_sec + 10.0:
            ros_node.sim_go_pub.publish(Bool(data=True))
            if not go_published:
                go_published = True

        unwrapped_env = env.unwrapped
        if hasattr(unwrapped_env, "scene") and "tiled_camera" in unwrapped_env.scene.keys():
            camera_data = unwrapped_env.scene["tiled_camera"].data.output["rgb"].detach().cpu().numpy().squeeze()
            if args_cli.save_cam:
                PIL_Image.fromarray(camera_data).save(os.path.join(camera_out_dir, f"frame_{frame_count}.png"))
            ros_node.publish_cam(camera_data, frame_count)
        frame_count += 1

        if args_cli.video:
            timestep += 1
            if timestep == args_cli.video_length:
                break

        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

        if args_cli.log:
            if term or trunc:
                num_episode += 1
                logger.save()
                if num_episode >= args_cli.log:
                    break
            if isinstance(info, dict) and "metrics" in info:
                logger.log(info["metrics"])

    env.close()
    ros_node.destroy_node()
    rclpy.shutdown()
    simulation_app.close()


if __name__ == "__main__":
    main()
