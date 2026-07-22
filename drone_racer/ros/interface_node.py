# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Isaac Sim <-> ROS 2 bridge node for external autonomy stacks.

This is the main entry point for running an Isaac Lab drone-racing
environment as a live ROS 2 bridge. The node:

- Launches and steps the Isaac Lab task simulation.
- Ingests RC override or direct motor-action commands from an external
  autonomy stack.
- Falls back to hover (zero actions) when no fresh commands are received.
- Publishes rich telemetry: drone state, full observations, camera images,
  scene target poses, ground-truth data, and latency diagnostics.

Import order matters: IsaacLab modules that depend on Omniverse Kit
(``isaaclab.envs``, ``isaaclab_tasks``, ``tasks``) must be imported AFTER
``AppLauncher`` starts.  Only ``isaaclab.app`` is safe to import at module
level.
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
from drone_racer.utils.launcher_cli import add_isaac_launcher_args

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
    """Background thread that tails the Kit log and shows startup progress."""

    def __init__(self):
        self._stop = threading.Event()
        self._phase = "Launching Isaac Sim..."
        self._shader_secs = 0
        self._thread = None
        self._start_time = time.monotonic()

    def start(self):
        """Begin the background monitoring thread."""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self, final_msg: str = ""):
        """Stop monitoring and optionally print a final status message."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        sys.stderr.write(f"{_CLEAR_LINE}")
        if final_msg:
            print(final_msg)

    def set_phase(self, phase: str):
        """Update the user-visible progress label."""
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
parser.add_argument(
    "--no-auto-reset-on-done",
    action="store_true",
    default=False,
    help="Disable auto-reset on episode done (crash/timeout); only /sim/reset triggers respawn. Default: auto-reset on.",
)
parser.add_argument(
    "--run-dir",
    type=str,
    default=os.environ.get("ISAAC_RUN_DIR", ""),
    help="If set, use <run-dir>/{logs,wandb,checkpoints,videos,evals}/ for artifacts (see utils.run_output).",
)
parser.add_argument(
    "--wandb",
    action="store_true",
    default=False,
    help="Log scalars to Weights & Biases (group WANDB_GROUP_ROS; set WANDB_PROJECT / API key).",
)
parser.add_argument(
    "--deployment-hf-push",
    action="store_true",
    default=False,
    help="Mirror deployment_events.jsonl to HF_DEPLOYMENT_REPO (requires huggingface_hub + token).",
)

add_isaac_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

try:
    import rclpy  # noqa: F401
except ModuleNotFoundError:
    print(
        "\n  rclpy not found. From this repo root: activate the Isaac venv, source ROS 2, then run the bridge, e.g.:\n"
        "    cd isaac_drone_racer_private && source env_isaaclab/bin/activate\n"
        "    source /opt/ros/humble/setup.bash\n"
        "    PYTHONPATH=$PWD:$PYTHONPATH python drone_racer/ros/interface_node.py ...\n",
        file=sys.stderr,
    )
    sys.exit(1)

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

import gymnasium as gym
import numpy as np
import torch
from PIL import Image as PIL_Image

import isaaclab_tasks  # noqa: F401 – registers gymnasium envs
import rclpy
import drone_racer  # noqa: F401 – registers project-local envs
from collections import deque
from cv_bridge import CvBridge
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import (
    Pose, PoseStamped, Twist, TwistStamped, Vector3, Vector3Stamped,
)
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab_tasks.utils import parse_env_cfg
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import Bool, Float32, Float32MultiArray, Int32
from drone_racer.utils.logger import CSVLogger

try:
    from idr_autonomy_msgs.msg import DroneState
except ImportError:
    try:
        from autonomy_msgs.msg import DroneState
    except ImportError:
        DroneState = None

try:
    from idr_autonomy_msgs.msg import GateDetection
except ImportError:
    try:
        from autonomy_msgs.msg import GateDetection
    except ImportError:
        GateDetection = None

try:
    from mavros_msgs.msg import OverrideRCIn
except ImportError:
    OverrideRCIn = None


# Observation vector layout — first 16 elements from the environment.
OBS_MAP = {
    "pos": (0, 3),
    "quat": (3, 7),
    "lin_v": (7, 10),
    "ang_v": (10, 13),
    "goal_b": (13, 16),
}
assert sum((e - s) for s, e in OBS_MAP.values()) == 16

# Allocation matrix: [roll, pitch, thrust, yaw] → [FL, FR, RR, RL].
# ENU Z-up: +pitch = nose down. Matches _sim.yaml / pd_control_node mix.
A_DEFAULT = np.array(
    [
        [+1.0, -1.0, 1.0, +1.0],  # FL (Isaac action[0])
        [-1.0, -1.0, 1.0, -1.0],  # FR (Isaac action[1])
        [-1.0, +1.0, 1.0, +1.0],  # RR (Isaac action[2])
        [+1.0, +1.0, 1.0, -1.0],  # RL (Isaac action[3])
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
    """Convert an RC command vector to per-motor actions via the allocation matrix.

    Args:
        rc_vec: RC input as ``[roll, pitch, throttle, yaw]`` in [-1, 1].
        a: Allocation matrix mapping RC channels to motors (4x4).
        rc_gains: Per-channel gain applied before mixing.
        action_min: Unused; kept for API compatibility.
        action_max: Unused; kept for API compatibility.

    Returns:
        4-element array of per-motor actions in [-1, 1], ordered
        ``[FL, FR, RR, RL]``.
    """
    u = rc_vec * rc_gains
    return _airmode_mix(a.astype(np.float64), float(u[0]), float(u[1]),
                        float(u[2]), float(u[3]))


class RCBuffer:
    """Thread-safe buffer for the latest RC input with staleness timeout.

    Stores a 4-element RC command vector ``[roll, pitch, throttle, yaw]``
    and tracks whether the most recent update is still within the
    freshness window.

    Args:
        timeout_sec: Seconds after the last ``update()`` before the command
            is considered stale.
    """

    def __init__(self, timeout_sec: float = 0.5):
        self._rc = np.zeros(4, dtype=np.float32)
        self._has_cmd = False
        self._last_update = 0.0
        self._timeout_sec = float(timeout_sec)

    def update(self, arr):
        """Store a normalized RC command (4 floats in [-1, 1])."""
        if arr is None or len(arr) < 4:
            return
        self._rc = np.array(arr[:4], dtype=np.float32)
        self._has_cmd = True
        self._last_update = time.monotonic()

    def update_from_pwm(self, channels):
        """Convert PWM microsecond channels to normalized [-1, 1] and store.

        Uses Betaflight-linear mapping: ``(PWM - 1500) / 500``.
        Mid-stick (1500 µs) maps to 0.0 (hover).

        Args:
            channels: Sequence of at least 4 PWM values (µs).
        """
        if channels is None or len(channels) < 4:
            return
        roll = np.clip((float(channels[0]) - 1500.0) / 500.0, -1.0, 1.0)
        pitch = np.clip((float(channels[1]) - 1500.0) / 500.0, -1.0, 1.0)
        throttle = np.clip((float(channels[2]) - 1500.0) / 500.0, -1.0, 1.0)
        yaw = np.clip((float(channels[3]) - 1500.0) / 500.0, -1.0, 1.0)
        self.update([roll, pitch, throttle, yaw])

    def get(self):
        """Return the latest RC command and whether it is still fresh.

        Returns:
            Tuple of ``(rc_vec, is_fresh)`` where *rc_vec* is a 4-element
            float32 array and *is_fresh* is ``True`` if the last update
            was within ``timeout_sec``.
        """
        if not self._has_cmd:
            return self._rc.copy(), False
        fresh = (time.monotonic() - self._last_update) <= self._timeout_sec
        return self._rc.copy(), fresh


class IsaacRosBridge(Node):
    """Main ROS 2 node bridging Isaac Sim telemetry and external commands.

    This node runs inside the Isaac Sim process and acts as the bidirectional
    link between the simulated drone environment and any external ROS 2
    autonomy stack.

    Subscribed Topics:
        ``/rc/override`` (``OverrideRCIn`` or ``Float32MultiArray``):
            RC channel commands; PWM values converted via
            ``RCBuffer.update_from_pwm``.
        ``rc/cmd_pwm`` (``OverrideRCIn``):
            Alternative RC PWM topic (Betaflight convention).
        ``/rc/override_legacy`` (``Float32MultiArray``):
            Legacy normalized RC input fallback.
        ``/rc/motor_actions`` (``Float32MultiArray``):
            Direct 4-motor actions in [-1, 1] — highest priority input.
        ``/sim/reset`` (``Bool``):
            When ``True``, triggers an in-place environment reset (respawn).

    Published Topics:
        ``/drone/state/pose`` (``Pose``):
            Drone position and orientation (quaternion).
        ``/drone/state/twist`` (``Twist``):
            Linear and angular velocity.
        ``/drone/state/goal_b`` (``Vector3``):
            Body-frame vector to the next gate/target.
        ``/drone/state/raw`` (``Float32MultiArray``):
            Raw 16-element observation vector.
        ``/drone/state/obs_full`` (``Float32MultiArray``):
            Full observation tensor (may exceed 16 elements).
        ``/drone/state/actions_cmd`` (``Float32MultiArray``):
            Actions applied this step.
        ``/drone/state/reward`` (``Float32``):
            Scalar reward from the environment.
        ``/drone/state/done`` (``Bool``):
            Whether the episode terminated or was truncated.
        ``/drone/state/rc_active`` (``Bool``):
            Whether a fresh command was used this step.
        ``/drone/scene/target_pose`` (``PoseStamped``):
            Next gate/target pose in world frame.
        ``/drone/scene/target_raw`` (``Float32MultiArray``):
            Raw target pose ``[x, y, z, qw, qx, qy, qz]``.
        ``/isaac/camera/image_raw`` (``sensor_msgs/Image``):
            Onboard camera RGB image (bridge_node republishes on
            ``/camera/image_raw``).
        ``/localization_msg`` (``DroneState``, conditional):
            Fused drone state for the main_flightstack pipeline. Only
            published when *publish_localization* is ``True`` and the
            ``DroneState`` message type is available.
        ``/sim/go`` (``Bool``):
            Readiness signal published after a configurable delay.
        ``/gt/pose`` (``PoseStamped``):
            Ground-truth pose from the physics engine.
        ``/gt/twist`` (``TwistStamped``):
            Ground-truth velocity (world-frame linear, body-frame angular).
        ``/gt/accel`` (``Vector3Stamped``):
            Finite-difference world-frame acceleration.
        ``/gt/motor_omega`` (``Float32MultiArray``):
            Ground-truth motor angular velocities.
        ``/gt/motor_thrust`` (``Float32MultiArray``):
            Ground-truth motor thrust/torque values.
        ``/gt/gates/poses`` (``Float32MultiArray``):
            All gate poses as a flat ``[N*7]`` array.
        ``/gt/gates/current_idx`` (``Int32``):
            Index of the next target gate.
        ``/gt/gates/passed`` (``Bool``):
            Gate-passed event flag.
        ``/gt/gates/missed`` (``Bool``):
            Gate-missed event flag.
        ``/gt/gates/keypoints`` (``Float32MultiArray``):
            All gates' 8 keypoints (4 inner + 4 outer) in world frame,
            flat ``[G*8*3]``.
        ``/gt/gates/target_keypoints_w`` (``Float32MultiArray``):
            Current target gate's 8 keypoints in world frame ``[24]``.
        ``/gt/gates/target_keypoints_b`` (``Float32MultiArray``):
            Current target gate's 8 keypoints in drone body frame ``[24]``.
        ``/gt/gates/target_inner_corners_w`` (``Float32MultiArray``):
            Current target gate's 4 inner corners in world frame ``[12]``.
        ``/gt/gates/target_outer_corners_w`` (``Float32MultiArray``):
            Current target gate's 4 outer corners in world frame ``[12]``.
        ``/gt/gate_detection`` (``GateDetection``, conditional):
            Full gate detection message with pose, corners, distance, etc.
            Only published when ``GateDetection`` msg type is available.
        ``/gt/gates/target_keypoints_2d`` (``Float32MultiArray``):
            8 keypoints projected to camera pixel coords ``[u0,v0,...,u7,v7]``
            (requires ``tiled_camera`` active in scene).
        ``/gt/gates/target_keypoints_visible`` (``Float32MultiArray``):
            Per-keypoint visibility (1.0 if in front of camera and within image).
        ``/gt/gates/annotated_image`` (``sensor_msgs/Image``):
            Camera image with keypoints overlaid (all visible gates).
        ``/diagnostics/latency`` (``DiagnosticArray``):
            Loop latency and sim-step timing diagnostics (~1 Hz).

    Args:
        rc_buffer: Shared buffer for RC commands.
        motor_actions_timeout_sec: Seconds before a ``/rc/motor_actions``
            message is considered stale.
        publish_localization: If ``True`` and ``DroneState`` is available,
            publish on ``/localization_msg``.
    """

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
        # bridge_node normalizes frame_id and republishes on /camera/image_raw
        self.image_pub = self.create_publisher(RosImage, "/isaac/camera/image_raw", 1)

        self.flightstack_state_pub = None
        if publish_localization and DroneState is not None:
            try:
                self.flightstack_state_pub = self.create_publisher(DroneState, "/localization_msg", 10)
            except Exception as e:
                self.get_logger().warn(
                    f"Cannot publish /localization_msg (type support mismatch): {e}. "
                    f"Bridge node will relay state instead."
                )
                self.flightstack_state_pub = None

        self.gt_pose_pub = self.create_publisher(PoseStamped, "/gt/pose", 10)
        self.gt_twist_pub = self.create_publisher(TwistStamped, "/gt/twist", 10)
        self.gt_accel_pub = self.create_publisher(Vector3Stamped, "/gt/accel", 10)
        self.gt_motor_omega_pub = self.create_publisher(Float32MultiArray, "/gt/motor_omega", 10)
        self.gt_motor_thrust_pub = self.create_publisher(Float32MultiArray, "/gt/motor_thrust", 10)
        self.gt_gates_poses_pub = self.create_publisher(Float32MultiArray, "/gt/gates/poses", 10)
        self.gt_gates_current_idx_pub = self.create_publisher(Int32, "/gt/gates/current_idx", 10)
        self.gt_gates_passed_pub = self.create_publisher(Bool, "/gt/gates/passed", 10)
        self.gt_gates_missed_pub = self.create_publisher(Bool, "/gt/gates/missed", 10)
        self.gt_gates_keypoints_pub = self.create_publisher(Float32MultiArray, "/gt/gates/keypoints", 10)
        self.gt_target_keypoints_w_pub = self.create_publisher(Float32MultiArray, "/gt/gates/target_keypoints_w", 10)
        self.gt_target_keypoints_b_pub = self.create_publisher(Float32MultiArray, "/gt/gates/target_keypoints_b", 10)
        self.gt_target_inner_corners_w_pub = self.create_publisher(Float32MultiArray, "/gt/gates/target_inner_corners_w", 10)
        self.gt_target_outer_corners_w_pub = self.create_publisher(Float32MultiArray, "/gt/gates/target_outer_corners_w", 10)

        self.gt_target_keypoints_2d_pub = self.create_publisher(Float32MultiArray, "/gt/gates/target_keypoints_2d", 10)
        self.gt_target_keypoints_visible_pub = self.create_publisher(Float32MultiArray, "/gt/gates/target_keypoints_visible", 10)
        self.gt_annotated_image_pub = self.create_publisher(RosImage, "/gt/gates/annotated_image", 1)

        self.gate_detection_pub = None
        if GateDetection is not None:
            try:
                self.gate_detection_pub = self.create_publisher(GateDetection, "/gt/gate_detection", 10)
            except Exception:
                self.gate_detection_pub = None

        self._kp_projector = None

        self._latency_diag_pub = self.create_publisher(DiagnosticArray, "/diagnostics/latency", 10)
        self._last_state_publish_mono = 0.0
        self._loop_latencies = deque(maxlen=200)
        self._step_wall_times = deque(maxlen=200)
        self._prev_lin_vel_w = None

        self.sim_go_pub = self.create_publisher(Bool, "/sim/go", 10)
        self._reset_requested = False
        self.create_subscription(Bool, "/sim/reset", self._on_reset, 10)

        try:
            if OverrideRCIn is not None:
                self.create_subscription(OverrideRCIn, "/rc/override", self._on_rc_pwm, 10)
                self.create_subscription(OverrideRCIn, "rc/cmd_pwm", self._on_rc_pwm, 10)
                self.create_subscription(Float32MultiArray, "/rc/override_legacy", self._on_rc, 10)
            else:
                self.create_subscription(Float32MultiArray, "/rc/override", self._on_rc, 10)
        except Exception:
            self.get_logger().warn("OverrideRCIn type support unavailable, using Float32MultiArray fallback")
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
            now = time.monotonic()
            if self._last_state_publish_mono > 0.0:
                self._loop_latencies.append(now - self._last_state_publish_mono)
            self._motor_actions_time = now

    def get_motor_actions_if_fresh(self):
        """Return 4-D motor actions if ``/rc/motor_actions`` was received recently.

        Returns:
            A copy of the latest 4-element motor-action array, or ``None``
            if no message has been received or the last one is stale.
        """
        if self._motor_actions is None:
            return None
        if (time.monotonic() - self._motor_actions_time) > self._motor_actions_timeout:
            return None
        return self._motor_actions.copy()

    def publish_cam(self, img: np.ndarray, frame_id: int):
        """Publish an RGB camera image to ``/isaac/camera/image_raw``.

        Args:
            img: H×W×3 numpy array (uint8 or convertible).
            frame_id: Monotonic frame counter used as ``frame_id`` in the header.
        """
        try:
            ros_msg = self._bridge.cv2_to_imgmsg(img.astype(np.uint8), encoding="rgb8")
        except Exception:
            return
        ros_msg.header.stamp = self.get_clock().now().to_msg()
        ros_msg.header.frame_id = f"camera_{frame_id}"
        self.image_pub.publish(ros_msg)

    def publish_state(self, obs_np: np.ndarray, obs_full_np: np.ndarray | None = None):
        """Publish drone state derived from the 16-element observation vector.

        Publishes decomposed messages (pose, twist, goal) as well as the raw
        and full observation arrays. Optionally publishes ``/localization_msg``
        for the main_flightstack pipeline.

        Args:
            obs_np: 16-element observation vector (pos, quat, lin_v, ang_v,
                goal_b).
            obs_full_np: Full observation tensor from the environment (may
                include additional features beyond the core 16).
        """
        self._last_state_publish_mono = time.monotonic()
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
        """Publish the next gate/target pose as ``PoseStamped`` and raw array.

        Args:
            target_pose: 7-element array ``[x, y, z, qw, qx, qy, qz]``, or
                ``None`` to skip.
        """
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
        """Publish per-step metadata: applied actions, reward, done flag, RC status.

        Args:
            actions_np: 4-element action array applied this step.
            reward_value: Scalar reward from the environment.
            done: Whether the episode ended (terminated or truncated).
            rc_active: Whether a fresh command was available.
        """
        self.state_actions_pub.publish(Float32MultiArray(data=actions_np.astype(np.float32).tolist()))
        self.state_reward_pub.publish(Float32(data=float(reward_value)))
        self.state_done_pub.publish(Bool(data=bool(done)))
        self.state_rc_active_pub.publish(Bool(data=bool(rc_active)))

    def publish_ground_truth(self, env):
        """Publish rich ground-truth data from the Isaac Sim environment.

        Extracts pose, velocity, acceleration, motor states, and gate
        tracking data directly from the physics engine and publishes
        them on ``/gt/*`` topics.

        Args:
            env: The (possibly wrapped) gymnasium environment.
        """
        uw = env.unwrapped
        stamp = self.get_clock().now().to_msg()

        if not (hasattr(uw, "scene") and "robot" in uw.scene.keys()):
            return

        robot = uw.scene["robot"]
        rd = robot.data

        pos = rd.root_pos_w[0].detach().cpu().numpy()
        quat = rd.root_quat_w[0].detach().cpu().numpy()
        gt_pose = PoseStamped()
        gt_pose.header.stamp = stamp
        gt_pose.header.frame_id = "map"
        gt_pose.pose.position.x = float(pos[0])
        gt_pose.pose.position.y = float(pos[1])
        gt_pose.pose.position.z = float(pos[2])
        gt_pose.pose.orientation.w = float(quat[0])
        gt_pose.pose.orientation.x = float(quat[1])
        gt_pose.pose.orientation.y = float(quat[2])
        gt_pose.pose.orientation.z = float(quat[3])
        self.gt_pose_pub.publish(gt_pose)

        lin_vel_w = rd.root_lin_vel_w[0].detach().cpu().numpy()
        ang_vel_b = rd.root_ang_vel_b[0].detach().cpu().numpy()
        gt_twist = TwistStamped()
        gt_twist.header.stamp = stamp
        gt_twist.header.frame_id = "map"
        gt_twist.twist.linear.x = float(lin_vel_w[0])
        gt_twist.twist.linear.y = float(lin_vel_w[1])
        gt_twist.twist.linear.z = float(lin_vel_w[2])
        gt_twist.twist.angular.x = float(ang_vel_b[0])
        gt_twist.twist.angular.y = float(ang_vel_b[1])
        gt_twist.twist.angular.z = float(ang_vel_b[2])
        self.gt_twist_pub.publish(gt_twist)

        try:
            dt = uw.step_dt
        except AttributeError:
            dt = uw.physics_dt
        if self._prev_lin_vel_w is not None and dt > 0:
            accel = (lin_vel_w - self._prev_lin_vel_w) / dt
            gt_accel = Vector3Stamped()
            gt_accel.header.stamp = stamp
            gt_accel.header.frame_id = "map"
            gt_accel.vector.x = float(accel[0])
            gt_accel.vector.y = float(accel[1])
            gt_accel.vector.z = float(accel[2])
            self.gt_accel_pub.publish(gt_accel)
        self._prev_lin_vel_w = lin_vel_w.copy()

        try:
            action_term = uw.action_manager.get_term("control")
            omega = action_term._motor.omega[0].detach().cpu().numpy()
            thrust_torque = action_term._processed_actions[0].detach().cpu().numpy()
            self.gt_motor_omega_pub.publish(
                Float32MultiArray(data=omega.astype(np.float32).tolist()))
            self.gt_motor_thrust_pub.publish(
                Float32MultiArray(data=thrust_torque.astype(np.float32).tolist()))
        except (AttributeError, KeyError):
            pass

        try:
            cmd_term = uw.command_manager.get_term("target")
            track = cmd_term.track
            all_pos = track.data.object_com_pos_w[0].detach().cpu().numpy()
            all_quat = track.data.object_quat_w[0].detach().cpu().numpy()
            gate_data = np.concatenate([all_pos, all_quat], axis=1).flatten()
            self.gt_gates_poses_pub.publish(
                Float32MultiArray(data=gate_data.astype(np.float32).tolist()))
            gate_idx = int(cmd_term.next_gate_idx[0].item())
            self.gt_gates_current_idx_pub.publish(Int32(data=gate_idx))
            self.gt_gates_passed_pub.publish(Bool(data=bool(cmd_term.gate_passed[0].item())))
            self.gt_gates_missed_pub.publish(Bool(data=bool(cmd_term.gate_missed[0].item())))

            cam_kwargs = self._get_camera_data(uw)
            self._publish_gate_keypoints(cmd_term, robot, stamp, gate_idx, **cam_kwargs)
        except (AttributeError, KeyError):
            pass

    @staticmethod
    def _get_camera_data(uw) -> dict:
        """Extract camera image, pose, and intrinsics from the unwrapped env.

        Returns a dict of keyword arguments suitable for passing directly to
        :meth:`_publish_gate_keypoints`.  Returns an empty dict if the camera
        is not available.
        """
        try:
            if not (hasattr(uw, "scene") and "tiled_camera" in uw.scene.keys()):
                return {}
            cam = uw.scene["tiled_camera"]
            image = cam.data.output["rgb"][0].detach().cpu().numpy()

            cam_pos = cam.data.pos_w[0].detach().cpu().numpy()
            cam_quat = cam.data.quat_w[0].detach().cpu().numpy()

            K = None
            if hasattr(cam.data, "intrinsic_matrices") and cam.data.intrinsic_matrices is not None:
                K = cam.data.intrinsic_matrices[0].detach().cpu().numpy()

            return {
                "camera_image": image,
                "camera_pos_w": cam_pos,
                "camera_quat_w": cam_quat,
                "intrinsic_matrix": K,
            }
        except Exception:
            return {}

    def _publish_gate_keypoints(
        self, cmd_term, robot, stamp, gate_idx: int,
        camera_image: np.ndarray | None = None,
        camera_pos_w: np.ndarray | None = None,
        camera_quat_w: np.ndarray | None = None,
        intrinsic_matrix: np.ndarray | None = None,
    ):
        """Publish ground-truth gate keypoints on ``/gt/gates/*`` topics.

        Publishes keypoints for all gates and for the current target gate in
        world, body, and (optionally) 2D pixel frames.  Also populates the
        ``GateDetection`` message and annotated camera image.

        Args:
            cmd_term: The ``GateTargetingCommand`` command term.
            robot: The robot articulation asset.
            stamp: ROS timestamp for message headers.
            gate_idx: Current target gate index.
            camera_image: Optional H×W×3 uint8 RGB camera frame (env 0).
            camera_pos_w: Camera world position ``(3,)`` — needed for 2D projection.
            camera_quat_w: Camera world quaternion ``(4,)`` ``[w,x,y,z]``.
            intrinsic_matrix: Optional 3×3 intrinsic matrix override.
        """
        import isaaclab.utils.math as sim_math

        target_kp_w = cmd_term.target_gate_keypoints_w[0].detach().cpu().numpy()  # (8, 3)

        self.gt_target_keypoints_w_pub.publish(
            Float32MultiArray(data=target_kp_w.flatten().astype(np.float32).tolist())
        )
        inner_w = target_kp_w[:4]
        outer_w = target_kp_w[4:]
        self.gt_target_inner_corners_w_pub.publish(
            Float32MultiArray(data=inner_w.flatten().astype(np.float32).tolist())
        )
        self.gt_target_outer_corners_w_pub.publish(
            Float32MultiArray(data=outer_w.flatten().astype(np.float32).tolist())
        )

        drone_pos = robot.data.root_pos_w[0]
        drone_quat = robot.data.root_quat_w[0]
        drone_quat_inv = sim_math.quat_inv(drone_quat.unsqueeze(0)).squeeze(0)

        kp_w_t = cmd_term.target_gate_keypoints_w[0]  # (8, 3)
        rel = kp_w_t - drone_pos.unsqueeze(0)
        kp_b = sim_math.quat_apply(
            drone_quat_inv.unsqueeze(0).expand(8, -1), rel
        ).detach().cpu().numpy()
        self.gt_target_keypoints_b_pub.publish(
            Float32MultiArray(data=kp_b.flatten().astype(np.float32).tolist())
        )

        all_kp = cmd_term.compute_all_gate_keypoints_w()  # (G, 8, 3)
        all_kp_np = all_kp.detach().cpu().numpy()
        self.gt_gates_keypoints_pub.publish(
            Float32MultiArray(data=all_kp_np.flatten().astype(np.float32).tolist())
        )

        if self.gate_detection_pub is not None:
            from geometry_msgs.msg import Point
            det = GateDetection()
            det.header.stamp = stamp
            det.header.frame_id = "map"
            det.gate_id = gate_idx
            det.source = 1  # SOURCE_SIM_GT
            det.detected = True
            det.confidence = 1.0
            det.tracking_confidence = 1.0

            center_w = cmd_term.command[0, :3].detach().cpu().numpy()
            det.center_point.x = float(center_w[0])
            det.center_point.y = float(center_w[1])
            det.center_point.z = float(center_w[2])

            gate_quat = cmd_term.command[0, 3:7].detach().cpu().numpy()
            det.pose.position.x = float(center_w[0])
            det.pose.position.y = float(center_w[1])
            det.pose.position.z = float(center_w[2])
            det.pose.orientation.w = float(gate_quat[0])
            det.pose.orientation.x = float(gate_quat[1])
            det.pose.orientation.y = float(gate_quat[2])
            det.pose.orientation.z = float(gate_quat[3])

            dist = float(np.linalg.norm(
                center_w - drone_pos.detach().cpu().numpy()
            ))
            det.distance = dist

            det.inner_corners = [
                Point(x=float(inner_w[i, 0]), y=float(inner_w[i, 1]), z=float(inner_w[i, 2]))
                for i in range(4)
            ]
            det.outer_corners = [
                Point(x=float(outer_w[i, 0]), y=float(outer_w[i, 1]), z=float(outer_w[i, 2]))
                for i in range(4)
            ]
            self.gate_detection_pub.publish(det)

        if camera_pos_w is not None and camera_quat_w is not None:
            self._publish_2d_keypoints(
                cmd_term, stamp, gate_idx, camera_image,
                camera_pos_w, camera_quat_w, intrinsic_matrix,
            )

    def _publish_2d_keypoints(
        self, cmd_term, stamp, gate_idx: int,
        camera_image: np.ndarray | None,
        camera_pos_w: np.ndarray,
        camera_quat_w: np.ndarray,
        intrinsic_matrix: np.ndarray | None,
    ):
        """Project keypoints to 2D and publish pixel coords + annotated image."""
        from drone_racer.assets.cameras import A2RL_CAMERA
        from drone_racer.utils.gate_keypoint_projector import GateKeypointProjector

        if self._kp_projector is None:
            if intrinsic_matrix is not None and camera_image is not None:
                # Live sensor intrinsics + frame size from the sim camera.
                self._kp_projector = GateKeypointProjector(
                    fx=float(intrinsic_matrix[0, 0]),
                    fy=float(intrinsic_matrix[1, 1]),
                    cx=float(intrinsic_matrix[0, 2]),
                    cy=float(intrinsic_matrix[1, 2]),
                    width=camera_image.shape[1],
                    height=camera_image.shape[0],
                )
            else:
                spec = A2RL_CAMERA
                self._kp_projector = GateKeypointProjector(
                    fx=spec.fx, fy=spec.fy, cx=spec.cx, cy=spec.cy,
                    width=spec.width, height=spec.height,
                )

        result = self._kp_projector.project(
            cmd_term,
            camera_pos_w=camera_pos_w,
            camera_quat_w=camera_quat_w,
            env_id=0,
            image=camera_image,
            all_gates=True,
        )

        pixels_flat = result.pixels_2d.flatten().astype(np.float32).tolist()
        self.gt_target_keypoints_2d_pub.publish(Float32MultiArray(data=pixels_flat))

        vis_flat = result.visible.astype(np.float32).tolist()
        self.gt_target_keypoints_visible_pub.publish(Float32MultiArray(data=vis_flat))

        if result.image_annotated is not None:
            for gate_info in result.all_gates:
                if gate_info["gate_idx"] == result.gate_idx:
                    continue
                GateKeypointProjector.draw_keypoints(
                    result.image_annotated,
                    gate_info["pixels_2d"],
                    gate_info["visible"],
                    gate_info["gate_idx"],
                    inner_color=(0, 200, 200),
                    outer_color=(200, 200, 0),
                    radius=4,
                    thickness=1,
                )
            try:
                ann_msg = self._bridge.cv2_to_imgmsg(
                    result.image_annotated.astype(np.uint8), encoding="rgb8"
                )
                ann_msg.header.stamp = stamp
                ann_msg.header.frame_id = "camera_annotated"
                self.gt_annotated_image_pub.publish(ann_msg)
            except Exception:
                pass

    def publish_latency_diagnostics(self, step_wall_time: float):
        """Publish latency diagnostics on ``/diagnostics/latency`` (~1 Hz).

        Tracks both the full command-loop latency (state publish to motor
        command receipt) and per-step wall-clock time, reporting mean, min,
        max, and p99 statistics.

        Args:
            step_wall_time: Wall-clock duration of the most recent sim step
                in seconds.
        """
        self._step_wall_times.append(step_wall_time)

        if not hasattr(self, "_last_diag_time"):
            self._last_diag_time = 0.0
        now = time.monotonic()
        if now - self._last_diag_time < 1.0:
            return
        self._last_diag_time = now

        def _stats(buf):
            if not buf:
                return {"mean": 0.0, "min": 0.0, "max": 0.0, "p99": 0.0, "n": 0}
            arr = np.array(buf)
            return {
                "mean": float(np.mean(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "p99": float(np.percentile(arr, 99)),
                "n": len(arr),
            }

        loop_stats = _stats(self._loop_latencies)
        step_stats = _stats(self._step_wall_times)

        diag = DiagnosticArray()
        diag.header.stamp = self.get_clock().now().to_msg()

        loop_status = DiagnosticStatus()
        loop_status.name = "isaac_bridge/loop_latency"
        loop_status.hardware_id = "sim"
        loop_status.level = DiagnosticStatus.OK
        if loop_stats["mean"] > 0.05:
            loop_status.level = DiagnosticStatus.WARN
        if loop_stats["mean"] > 0.1:
            loop_status.level = DiagnosticStatus.ERROR
        loop_status.message = f"mean={loop_stats['mean']*1000:.1f}ms p99={loop_stats['p99']*1000:.1f}ms"
        loop_status.values = [
            KeyValue(key="mean_ms", value=f"{loop_stats['mean']*1000:.2f}"),
            KeyValue(key="min_ms", value=f"{loop_stats['min']*1000:.2f}"),
            KeyValue(key="max_ms", value=f"{loop_stats['max']*1000:.2f}"),
            KeyValue(key="p99_ms", value=f"{loop_stats['p99']*1000:.2f}"),
            KeyValue(key="samples", value=str(loop_stats["n"])),
        ]

        step_status = DiagnosticStatus()
        step_status.name = "isaac_bridge/step_wall_time"
        step_status.hardware_id = "sim"
        step_status.level = DiagnosticStatus.OK
        step_hz = 1.0 / step_stats["mean"] if step_stats["mean"] > 0 else 0.0
        step_status.message = f"mean={step_stats['mean']*1000:.1f}ms ({step_hz:.0f} Hz)"
        step_status.values = [
            KeyValue(key="mean_ms", value=f"{step_stats['mean']*1000:.2f}"),
            KeyValue(key="min_ms", value=f"{step_stats['min']*1000:.2f}"),
            KeyValue(key="max_ms", value=f"{step_stats['max']*1000:.2f}"),
            KeyValue(key="hz", value=f"{step_hz:.1f}"),
        ]

        diag.status = [loop_status, step_status]
        self._latency_diag_pub.publish(diag)

        if loop_stats["mean"] > 0.05 and loop_stats["n"] > 10:
            self.get_logger().warn(
                f"High loop latency: mean={loop_stats['mean']*1000:.1f}ms "
                f"p99={loop_stats['p99']*1000:.1f}ms"
            )


def _get_target_pose_from_env(env):
    """Extract the current target command pose from the environment.

    Returns:
        7-element numpy array ``[x, y, z, qw, qx, qy, qz]`` or ``None``
        if the command manager or target term is unavailable.
    """
    try:
        if hasattr(env, "command_manager"):
            cmd_term = env.command_manager.get_term("target")
            if cmd_term is not None:
                return cmd_term.command[0].detach().cpu().numpy()
    except Exception:
        return None
    return None


def main():
    """Run the Isaac Sim ROS bridge main loop.

    Initializes the environment, ROS 2 node, and executor, then enters the
    simulation loop. Each iteration publishes telemetry, reads commands,
    steps the physics, and handles resets/logging/video.
    """
    global _monitor

    if args_cli.log and args_cli.num_envs and args_cli.num_envs > 1:
        raise ValueError("Logging is only supported for a single agent. Set --num_envs to 1.")

    _monitor.set_phase("Parsing environment config...")
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    task_safe = (args_cli.task or "default").replace("/", "_")
    run_dir_arg = (getattr(args_cli, "run_dir", None) or "").strip()
    paths = None
    if run_dir_arg:
        from drone_racer.utils.run_output import ensure_run_subdirs

        paths = ensure_run_subdirs(run_dir_arg)
        log_dir = os.path.join(str(paths.logs), "ros_bridge", task_safe)
    else:
        log_dir = os.path.abspath(os.path.join("logs", "ros_bridge", args_cli.task or "default"))
    os.makedirs(log_dir, exist_ok=True)

    deploy_rec = None
    if paths is not None:
        from drone_racer.utils.evals import DeploymentEventRecorder

        deploy_rec = DeploymentEventRecorder(
            paths.evals,
            source="ros_bridge",
            push_hf=getattr(args_cli, "deployment_hf_push", False),
        )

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
        if paths is not None:
            vid_folder = os.path.join(str(paths.videos), "ros_bridge", "play")
        else:
            vid_folder = os.path.join(log_dir, "videos", "play")
        os.makedirs(vid_folder, exist_ok=True)
        video_kwargs = {
            "video_folder": vid_folder,
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    _monitor.set_phase("Initializing ROS 2 bridge node...")
    rclpy.init(args=None)
    wb_run = None
    if getattr(args_cli, "wandb", False):
        from drone_racer.utils.wandb_utils import init_wandb_ros

        wb_run = init_wandb_ros(
            task=args_cli.task,
            run_dir_wandb=str(paths.wandb) if paths is not None else None,
        )
    rc_buffer = RCBuffer(timeout_sec=args_cli.rc_timeout)
    publish_loc = not getattr(args_cli, "bridge_mode", False)
    ros_node = IsaacRosBridge(rc_buffer, publish_localization=publish_loc)
    executor = SingleThreadedExecutor()
    executor.add_node(ros_node)

    _monitor.set_phase("Resetting environment (first physics step)...")
    obs, _ = env.reset()

    _obs_t = obs[next(iter(obs))] if isinstance(obs, dict) else obs

    # Warm-up: step with idle throttle so the reset writes propagate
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

    if paths is not None:
        camera_out_dir = os.path.join(str(paths.videos), "camerapov", task_safe)
    else:
        camera_out_dir = f"camerapov/{args_cli.task}"
    if args_cli.save_cam:
        os.makedirs(camera_out_dir, exist_ok=True)

    # Block until the first /rc/motor_actions arrives so the sim doesn't
    # run uncontrolled before the flight stack is ready.
    wait_start = time.monotonic()
    # TODO: Make wait_timeout_sec configurable via CLI argument.
    wait_timeout_sec = 30.0
    last_warn = 0.0
    print(f"  {_DIM}Waiting for first /rc/motor_actions before stepping sim...{_RESET}", flush=True)
    print(f"  {_DIM}  -> Start the flight stack in another terminal (see below).{_RESET}", flush=True)
    while simulation_app.is_running():
        executor.spin_once(timeout_sec=0.01)
        elapsed = time.monotonic() - wait_start
        if elapsed > wait_timeout_sec:
            print(f"\n  {_RED}[NO COMMANDS]{_RESET} No /rc/motor_actions received in {wait_timeout_sec:.0f}s.", flush=True)
            print(f"  {_YELLOW}The drone will not move until the stack is running.{_RESET}", flush=True)
            print(f"  In a {_BOLD}second terminal{_RESET}, run:", flush=True)
            print(f"    {_CYAN}cd main_flightstack && source install/setup.bash && ./tests/scripts/run_stable_loop.sh{_RESET}", flush=True)
            print(f"  Or: ros2 launch autonomy_launch isaac_bridge.launch.py && ros2 launch autonomy_launch sim.launch.py fpv:=true", flush=True)
            print(f"  Then press Enter when prompted (or wait for /sim/go). Retrying...\n", flush=True)
            if deploy_rec is not None:
                deploy_rec.record(
                    "timeout",
                    f"No /rc/motor_actions within {wait_timeout_sec:.0f}s",
                    extra={"task": args_cli.task},
                )
            wait_start = time.monotonic()
        elif elapsed > 10.0 and elapsed - last_warn >= 10.0:
            last_warn = elapsed
            print(f"  {_YELLOW}Still waiting for /rc/motor_actions ({elapsed:.0f}s). Is the stack running in Terminal 2?{_RESET}", flush=True)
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

        if getattr(ros_node, "_reset_requested", False):
            try:
                with torch.inference_mode():
                    obs, _ = env.reset()
                _obs_t = obs[next(iter(obs))] if isinstance(obs, dict) else obs
                _obs_dev = _obs_t.device
                zero_act = torch.full((1, 4), -1.0, device=_obs_dev)
                warm_act = {a: zero_act for a in env.possible_agents} if hasattr(env, "possible_agents") else zero_act
                for _ in range(10):
                    with torch.inference_mode():
                        obs, _, _, _, _ = env.step(warm_act)
                ros_node._reset_requested = False
                print(f"  {_GREEN}[RESPAWN]{_RESET} Drone reset to start position.", flush=True)
            except Exception as e:
                print(f"  {_RED}[RESPAWN FAILED]{_RESET} env.reset() error: {e}", flush=True)
                if deploy_rec is not None:
                    deploy_rec.record("error", f"env.reset failed: {e}", extra={"where": "respawn"})
                ros_node._reset_requested = False
            continue

        if isinstance(obs, dict):
            obs_tensor = obs[next(iter(obs))]
        else:
            obs_tensor = obs

        obs_full = obs_tensor.detach().cpu().numpy().reshape(-1)
        obs_np = obs_full[:16] if obs_full.shape[0] >= 16 else np.pad(obs_full, (0, 16 - obs_full.shape[0]))
        ros_node.publish_state(obs_np, obs_full_np=obs_full)
        ros_node.publish_scene_target(_get_target_pose_from_env(env.unwrapped))

        # Priority: /rc/motor_actions > RC PWM override > hover (zero)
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
        ros_node.publish_ground_truth(env)
        step_wall = time.time() - start_time
        ros_node.publish_latency_diagnostics(step_wall)

        if (term or trunc) and not getattr(args_cli, "no_auto_reset_on_done", False):
            ros_node._reset_requested = True

        if deploy_rec is not None and term and not trunc:
            deploy_rec.record(
                "crash",
                "episode terminated (collision / failure)",
                extra={"timestep": frame_count, "reward": rew_value},
            )

        if wb_run is not None and frame_count % 50 == 0:
            from drone_racer.utils.wandb_utils import log_safe

            log_safe(
                wb_run,
                {
                    "ros/reward": rew_value,
                    "ros/step_wall_s": step_wall,
                    "ros/rc_active": float(has_cmd),
                },
                step=frame_count,
            )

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

    if wb_run is not None:
        from drone_racer.utils.wandb_utils import finish_safe

        finish_safe(wb_run)
    env.close()
    ros_node.destroy_node()
    rclpy.shutdown()
    simulation_app.close()


if __name__ == "__main__":
    main()
