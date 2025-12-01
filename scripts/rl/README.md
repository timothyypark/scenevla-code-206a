# Drone Racer RL Training & Evaluation Scripts

This directory contains scripts for training, evaluating, and deploying RL policies for autonomous drone racing in Isaac Lab.

## Table of Contents

1. [Quick Start](#quick-start)
2. [Understanding the RL Problem](#understanding-the-rl-problem)
3. [Scripts Overview](#scripts-overview)
4. [Training a New Policy](#training-a-new-policy)
5. [Playing/Evaluating a Policy](#playingevaluating-a-policy)
6. [Creating Custom Environments](#creating-custom-environments)
7. [ROS Integration & Custom Control](#ros-integration--custom-control)
8. [Troubleshooting](#troubleshooting)

---

## Quick Start

```bash
cd isaac_drone_racer

# Train on default track (7 gates)
python scripts/rl/train.py --task Isaac-Drone-Racer-v0 --headless --num_envs 4096

# Train on full A2RL track (11 gates, camera enabled in play mode)
python scripts/rl/train.py --task Isaac-Drone-Racer-A2RL-full-v5 --headless --num_envs 4096

# Play with trained policy
python scripts/rl/play.py --task Isaac-Drone-Racer-Play-v0 --num_envs 1

# Play with ROS bridge for external control
python scripts/rl/play_ros.py --task Isaac-Drone-Racer-A2RL-full-Play-v5 --num_envs 1
```

---

## Understanding the RL Problem

### Objective

Train a quadrotor to fly through a sequence of gates as fast as possible while avoiding collisions.

### State Space (Observations)

The policy receives a **20-dimensional observation vector**:

| Index | Name | Dimension | Description |
|-------|------|-----------|-------------|
| 0-2 | `position` | 3 | World-frame position (x, y, z) |
| 3-6 | `attitude` | 4 | Quaternion orientation (w, x, y, z) |
| 7-9 | `lin_vel` | 3 | Body-frame linear velocity |
| 10-12 | `ang_vel` | 3 | Body-frame angular velocity |
| 13-15 | `target_pos_b` | 3 | Body-frame vector to next gate |
| 16-19 | `actions` | 4 | Previous action (for action smoothness) |

### Action Space

The policy outputs **4 motor commands** in range [-1, 1]:

| Index | Motor Position |
|-------|---------------|
| 0 | Front-Right (FR) |
| 1 | Rear-Left (RL) |
| 2 | Front-Left (FL) |
| 3 | Rear-Right (RR) |

Actions are mapped to motor angular velocities: `ω = (action + 1) / 2 * ω_max` where `ω_max ≈ 5145 rad/s`.

### Reward Function

| Reward Term | Weight | Description |
|-------------|--------|-------------|
| `terminating` | -500 | Penalty for episode termination (crash/flyaway) |
| `ang_vel_l2` | -0.0001 | Small penalty for high angular velocities |
| `progress` | +20 | Reward for moving toward the next gate |
| `gate_passed` | +400 | Large reward for passing through a gate |
| `lookat_next` | +0.1 | Reward for pointing toward the next gate |

### Termination Conditions

| Condition | Description |
|-----------|-------------|
| `time_out` | Episode exceeds 20 seconds |
| `flyaway` | Drone flies >20m from current target gate |
| `collision` | Drone touches any obstacle (gates, ground) |

---

## Scripts Overview

### `train.py` — Train RL Policy

Trains a PPO agent using the skrl library.

```bash
python scripts/rl/train.py \
    --task Isaac-Drone-Racer-A2RL-full-v5 \
    --headless \
    --num_envs 4096 \
    --max_iterations 50000 \
    --seed 42
```

**Key Arguments:**
- `--task`: Gymnasium task ID (see task list below)
- `--num_envs`: Number of parallel environments (default: 4096)
- `--max_iterations`: Training iterations
- `--checkpoint`: Resume from checkpoint file
- `--seed`: Random seed (-1 for random)

**Output:** Checkpoints saved to `logs/skrl/drone_racer/<timestamp>_ppo_torch/checkpoints/`

### `play.py` — Evaluate Policy (No ROS)

Run trained policy in simulation without ROS integration.

```bash
python scripts/rl/play.py \
    --task Isaac-Drone-Racer-Play-v0 \
    --num_envs 1 \
    --checkpoint logs/skrl/drone_racer/<run>/checkpoints/agent_50000.pt
```

### `play_ros.py` — Evaluate with ROS Camera Streaming

Runs policy + publishes camera data to ROS. **Best for visualization.**

```bash
python scripts/rl/play_ros.py \
    --task Isaac-Drone-Racer-A2RL-full-Play-v5 \
    --num_envs 1
```

**Published Topics:**
- `/drone/state/pose` — `geometry_msgs/Pose`
- `/drone/state/twist` — `geometry_msgs/Twist`
- `/drone/state/goal_b` — `geometry_msgs/Vector3`
- `/drone/state/raw` — `std_msgs/Float32MultiArray`
- `/camera/image_raw` — `sensor_msgs/Image` (if camera enabled)

**Subscribed Topics:**
- `/rc/override` — `std_msgs/Float32MultiArray` [roll, pitch, thrust, yaw]

### `play_ros_bare.py` — Pure ROS Control (No RL Fallback)

**Purpose:** Test your own control algorithms (PID, MPC, etc.) from external ROS nodes.

- **No RL policy fallback** — If no RC command received, drone applies zero throttle
- Publishes state, subscribes to RC override
- Perfect for testing `main_flightstack/src/control` and `main_flightstack/src/planning`

```bash
# Terminal 1: Run simulator
python scripts/rl/play_ros_bare.py \
    --task Isaac-Drone-Racer-Play-v0 \
    --num_envs 1

# Terminal 2: Run your controller
ros2 run control autonomous_control_node
```

### `play_ros_bare_msgs.py` — Pure ROS Control with Custom Messages

Same as `play_ros_bare.py` but uses:
- `autonomy_msgs/DroneState` for state publishing
- `mavros_msgs/OverrideRCIn` for RC input

### `play_flightstack.py` — main_flightstack Integration ⭐ (Recommended)

**Purpose:** Proper integration with `main_flightstack/src/control` PID controller. Includes built-in gate planning.

```bash
# Terminal 1: Run simulator with internal gate planning
python scripts/rl/play_flightstack.py \
    --task Isaac-Drone-Racer-Play-v0 \
    --num_envs 1

# Terminal 2: Run PID controller from main_flightstack
source main_flightstack/install/setup.zsh
ros2 run control autonomous_control_node
```

**Features:**
- ✅ Correct topic names matching `autonomous_control_node.py`
- ✅ Uses `DroneState` and `OverrideRCIn` message types
- ✅ Built-in gate planning (publishes next gate as target)
- ✅ Optional external planning mode

**Published Topics:**
- `/localization_msg` — `autonomy_msgs/DroneState` (current state for control node)
- `/desired_pose` — `autonomy_msgs/DroneState` (target pose from gate planner)

**Subscribed Topics:**
- `rc/override` — `mavros_msgs/OverrideRCIn` (from control node)

**Arguments:**
- `--external-planner`: Disable internal gate planning, use external planner instead
- `--lookahead`: Gate planning lookahead distance (default: 2.0m)
- `--rc-timeout`: RC command timeout before hovering (default: 0.5s)

---

## Training a New Policy

### Step 1: Choose or Create a Task

Available training tasks:
- `Isaac-Drone-Racer-v0` — 7-gate default track
- `Isaac-Drone-Racer-A2RL-v1` — 10-gate A2RL track
- `Isaac-Drone-Racer-A2RL-v2` — 5-gate origin-centered track
- `Isaac-Drone-Racer-A2RL-loop-v4` — 8-gate loop track
- `Isaac-Drone-Racer-A2RL-full-v5` — 11-gate full track

### Step 2: Train

```bash
python scripts/rl/train.py \
    --task Isaac-Drone-Racer-A2RL-full-v5 \
    --num_envs 4096 \
    --max_iterations 100000
```

Training outputs:
```
logs/skrl/drone_racer/
└── 2025-11-30_12-30-00_ppo_torch/
    ├── checkpoints/
    │   ├── agent_10000.pt
    │   ├── agent_20000.pt
    │   └── best_agent.pt
    ├── params/
    │   ├── agent.yaml
    │   └── env.yaml
    └── events.out.tfevents.*
```

### Step 3: Play with Correct Checkpoint

⚠️ **IMPORTANT**: All tasks share the same checkpoint directory (`drone_racer`). When playing, you MUST specify the exact checkpoint:

```bash
# WRONG: May load checkpoint from different task!
python scripts/rl/play.py --task Isaac-Drone-Racer-A2RL-full-Play-v5 --num_envs 1

# CORRECT: Specify the exact checkpoint
python scripts/rl/play.py \
    --task Isaac-Drone-Racer-A2RL-full-Play-v5 \
    --checkpoint logs/skrl/drone_racer/2025-11-30_12-30-00_ppo_torch/checkpoints/agent_50000.pt \
    --num_envs 1
```

---

## Playing/Evaluating a Policy

### Common Issue: Wrong Checkpoint Loaded

**Symptom:** Trained on `Isaac-Drone-Racer-A2RL-full-v5` but drone follows the wrong route.

**Cause:** All tasks share `experiment.directory: "drone_racer"` in `skrl_cfg.yaml`. Without explicit `--checkpoint`, the script loads the **latest** checkpoint from ANY task.

**Solution:** Always specify `--checkpoint` explicitly:

```bash
python scripts/rl/play.py \
    --task Isaac-Drone-Racer-A2RL-full-Play-v5 \
    --checkpoint logs/skrl/drone_racer/<YOUR_TRAINING_RUN>/checkpoints/agent_50000.pt \
    --num_envs 1
```

### Train→Play Task Mapping

| Training Task | Play Task |
|---------------|-----------|
| `Isaac-Drone-Racer-v0` | `Isaac-Drone-Racer-Play-v0` |
| `Isaac-Drone-Racer-A2RL-v1` | `Isaac-Drone-Racer-A2RL-Play-v1` |
| `Isaac-Drone-Racer-A2RL-v2` | `Isaac-Drone-Racer-A2RL-Play-v2` |
| `Isaac-Drone-Racer-A2RL-cam-v3` | `Isaac-Drone-Racer-A2RL-cam-Play-v3` |
| `Isaac-Drone-Racer-A2RL-loop-v4` | `Isaac-Drone-Racer-A2RL-loop-Play-v4` |
| `Isaac-Drone-Racer-A2RL-full-v5` | `Isaac-Drone-Racer-A2RL-full-Play-v5` ⭐ |

⭐ Only `A2RL-full-Play-v5` has camera enabled in play mode.

---

## Creating Custom Environments

### Step 1: Create a New Configuration File

Copy an existing config and modify the track:

```python
# tasks/drone_racer/drone_racer_custom_cfg.py

import torch
from .drone_racer_env_cfg import *  # Import base classes

@configclass
class DroneRacerSceneCfg(InteractiveSceneCfg):
    # ... (keep ground, robot, sensors, lights)
    
    # Define your custom track
    track: RigidObjectCollectionCfg = generate_track(
        track_config={
            "1": {"pos": (0.0, 0.0, 1.0), "yaw": 0.0},           # Gate 1 at origin, 1m high
            "2": {"pos": (5.0, 0.0, 1.5), "yaw": 0.0},           # Gate 2 straight ahead
            "3": {"pos": (10.0, 3.0, 2.0), "yaw": torch.pi/4},   # Gate 3 turning right
            "4": {"pos": (10.0, 8.0, 1.5), "yaw": torch.pi/2},   # Gate 4 heading up
            # Add more gates as needed...
        }
    )
```

### Step 2: Register the Environment

Add to `tasks/drone_racer/__init__.py`:

```python
gym.register(
    id="Isaac-Drone-Racer-Custom-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.drone_racer_custom_cfg:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Custom-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.drone_racer_custom_cfg:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)
```

### Step 3: Train on Your Custom Track

```bash
python scripts/rl/train.py --task Isaac-Drone-Racer-Custom-v1 --num_envs 4096
```

### Gate Configuration Format

```python
track_config = {
    "gate_id": {
        "pos": (x, y, z),      # World position (meters)
        "yaw": angle,           # Rotation around Z-axis (radians)
    },
    ...
}
```

**Tips:**
- Gate numbering determines the sequence
- `yaw=0` means gate faces +X direction
- `yaw=π/2` means gate faces +Y direction
- Gate size is configurable via `gate_size` parameter (default: 1.5m)

---

## ROS Integration & Custom Control

### Using `play_flightstack.py` with main_flightstack (Recommended)

This is the recommended way to test the `main_flightstack` PID controller with Isaac Lab simulation.

**Architecture:**

```
┌──────────────────────────────────────────────────────────────────┐
│                    Isaac Lab Simulator                           │
│   ┌──────────────┐        ┌──────────────────────────────────┐   │
│   │ Physics Sim  │───────▶│  play_flightstack.py             │   │
│   │ (drone+gates)│        │  - Publishes /localization_msg   │   │
│   └──────────────┘        │  - Publishes /desired_pose       │   │
│                           │  - Subscribes rc/override        │   │
│                           └──────────────┬───────────────────┘   │
└──────────────────────────────────────────┼───────────────────────┘
                                           │ ROS 2
         ┌─────────────────────────────────┼─────────────────────┐
         │                                 │                     │
         ▼                                 ▼                     │
  /localization_msg                 /desired_pose                │
  (DroneState)                      (DroneState)                 │
         │                                 │                     │
         │    ┌────────────────────────────┘                     │
         │    │                                                  │
         ▼    ▼                                                  │
  ┌────────────────────────────────────────────────────────┐     │
  │           autonomous_control_node.py                   │     │
  │           (main_flightstack PID controller)            │     │
  │  - Subscribes: /localization_msg, /desired_pose        │     │
  │  - Computes: PID control (roll, pitch, yaw, thrust)    │     │
  │  - Publishes: rc/override (OverrideRCIn)               │     │
  └──────────────────────────┬─────────────────────────────┘     │
                             │                                   │
                             └───────────────────────────────────┘
                                        rc/override
```

**Step 1: Start the simulator**

```bash
cd isaac_drone_racer
python scripts/rl/play_flightstack.py \
    --task Isaac-Drone-Racer-Play-v0 \
    --num_envs 1 \
    --real-time
```

**Step 2: Start the PID controller**

```bash
source main_flightstack/install/setup.zsh
ros2 run control autonomous_control_node
```

**What happens:**
1. `play_flightstack.py` publishes drone state to `/localization_msg`
2. `play_flightstack.py` publishes next gate position to `/desired_pose`
3. `autonomous_control_node` computes PID control and publishes to `rc/override`
4. `play_flightstack.py` converts RC commands to motor actions

**Using external planner instead:**

If you want to use `autonomous_planning_node.py` from main_flightstack (with a CSV path):

```bash
# Terminal 1: Simulator (disable internal planner)
python scripts/rl/play_flightstack.py \
    --task Isaac-Drone-Racer-Play-v0 \
    --num_envs 1 \
    --external-planner

# Terminal 2: PID controller
ros2 run control autonomous_control_node

# Terminal 3: Path planner (uses paths/course_1.csv)
ros2 run planning autonomous_planning_node
```

---

### Legacy Scripts Architecture (play_ros_bare.py)

```
┌─────────────────────────────────────────────────────┐
│                Isaac Lab Simulator                  │
│  ┌──────────┐    ┌──────────┐    ┌───────────────┐  │
│  │ Physics  │───▶│   Env    │◀───│ RL Policy or  │  │
│  │ Engine   │    │  State   │    │ RC Override   │  │
│  └──────────┘    └────┬─────┘    └───────────────┘  │
└───────────────────────┼─────────────────────────────┘
                        │ ROS 2
        ┌───────────────┴───────────────┐
        ▼                               ▼
┌───────────────┐               ┌───────────────┐
│ /drone/state/ │               │ /rc/override  │
│   pose        │               │ [roll,pitch,  │
│   twist       │               │  thrust,yaw]  │
│   goal_b      │               └───────┬───────┘
│   raw         │                       ▲
└───────┬───────┘                       │
        │                               │
        ▼                               │
┌───────────────────────────────────────┴───────┐
│              Your Control Stack               │
│  ┌─────────┐    ┌──────────┐    ┌─────────┐   │
│  │ Planner │───▶│   PID    │───▶│ Mixer   │   │
│  │ (path)  │    │ Control  │    │(motors) │   │
│  └─────────┘    └──────────┘    └─────────┘   │
└───────────────────────────────────────────────┘
```

### Using `play_ros_bare.py` with Custom Controllers

1. **Start the simulator:**
   ```bash
   python scripts/rl/play_ros_bare.py \
       --task Isaac-Drone-Racer-Play-v0 \
       --num_envs 1
   ```

2. **In another terminal, source ROS and run your controller:**
   ```bash
   source main_flightstack/install/setup.zsh
   ros2 run control autonomous_control_node
   ```

3. **Your controller should:**
   - Subscribe to `/drone/state/pose`, `/drone/state/twist`, `/drone/state/goal_b`
   - Compute control commands
   - Publish to `/rc/override` as `Float32MultiArray` with 4 values: `[roll, pitch, thrust, yaw_rate]`

### RC Override Message Format

```python
from std_msgs.msg import Float32MultiArray

msg = Float32MultiArray()
msg.data = [
    roll,       # -1.0 to 1.0 (left/right)
    pitch,      # -1.0 to 1.0 (forward/backward)  
    thrust,     # -1.0 to 1.0 (0 = hover, mapped internally)
    yaw_rate    # -1.0 to 1.0 (rotation rate)
]
publisher.publish(msg)
```

### Example: Simple Hover Controller

```python
#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from std_msgs.msg import Float32MultiArray

class SimpleHoverController(Node):
    def __init__(self):
        super().__init__('hover_controller')
        self.pose_sub = self.create_subscription(
            Pose, '/drone/state/pose', self.pose_callback, 10)
        self.rc_pub = self.create_publisher(
            Float32MultiArray, '/rc/override', 10)
        self.target_z = 1.5  # Hover at 1.5m
        
    def pose_callback(self, msg):
        z = msg.position.z
        error = self.target_z - z
        thrust = 0.5 + 0.3 * error  # Simple P-controller
        thrust = max(-1.0, min(1.0, thrust))
        
        rc_msg = Float32MultiArray()
        rc_msg.data = [0.0, 0.0, thrust, 0.0]  # No roll/pitch/yaw
        self.rc_pub.publish(rc_msg)

def main():
    rclpy.init()
    node = SimpleHoverController()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
```

---

## Troubleshooting

### 1. "Environment `Isaac-Drone-Racer-X` doesn't exist"

**Cause:** Task not registered or typo in task name.

**Solution:** Check exact task ID in `tasks/drone_racer/__init__.py`

### 2. "tiled_camera not found" Error

**Cause:** Using play script with camera-disabled task.

**Solution:** 
- For camera: Use `Isaac-Drone-Racer-A2RL-full-Play-v5`
- For no camera: Other play tasks work fine

### 3. Trained Policy Follows Wrong Track

**Cause:** All tasks share same checkpoint directory. Wrong checkpoint loaded.

**Solution:** Always specify checkpoint explicitly:
```bash
--checkpoint logs/skrl/drone_racer/<YOUR_RUN>/checkpoints/agent_50000.pt
```

### 4. "A camera was spawned without --enable_cameras"

**Cause:** Camera-enabled task run without the flag.

**Solution:** 
- `play_ros.py` now enables cameras automatically
- For other scripts: add `--enable_cameras`

### 5. Drone Falls Immediately / No Response

**Cause:** Zero actions being sent (common in `play_ros_bare.py`)

**Solution:** 
- Ensure your controller is publishing to `/rc/override`
- Check thrust values are non-zero

### 6. Real-time Simulation Lag

**Solution:** 
- Use `--real-time` flag for 1:1 real-time
- Reduce `--num_envs` to 1 for evaluation

### 7. main_flightstack Integration: No RC Commands Received

**Symptom:** Using `play_flightstack.py` but drone doesn't respond to control.

**Causes:**
- Topic mismatch (older scripts use `/mavros/rc/override`, control node publishes to `rc/override`)
- QoS mismatch between nodes
- Control node not receiving `/localization_msg` or `/desired_pose`

**Solutions:**
1. Use `play_flightstack.py` which has correct topic names
2. Check nodes are running: `ros2 node list`
3. Check topic connections: `ros2 topic info /localization_msg`
4. Verify messages are flowing: `ros2 topic echo /localization_msg`

### 8. Control Node Says "Waiting for Pose/Planner callback"

**Cause:** Control node hasn't received localization or desired pose messages.

**Solution:**
1. Make sure `play_flightstack.py` is running first
2. Check topic: `ros2 topic echo /localization_msg`
3. If using `--external-planner`, run the planning node: `ros2 run planning autonomous_planning_node`

---

## File Reference

| File | Purpose |
|------|---------|
| `train.py` | PPO training with skrl |
| `play.py` | Policy evaluation (no ROS) |
| `play_ros.py` | Policy + ROS state pub + camera stream |
| `play_ros_bare.py` | ROS bridge only, external control (Float32MultiArray) |
| `play_ros_bare_msgs.py` | ROS bridge with DroneState/OverrideRCIn messages |
| `play_flightstack.py` | ⭐ main_flightstack integration with gate planning |

---

## See Also

- [`tasks/drone_racer/README.md`](../../tasks/drone_racer/README.md) — Environment configurations
- [`tasks/drone_racer/agents/skrl_cfg.yaml`](../../tasks/drone_racer/agents/skrl_cfg.yaml) — Training hyperparameters
- [skrl Documentation](https://skrl.readthedocs.io/)
- [IsaacLab Documentation](https://isaac-sim.github.io/IsaacLab/)

