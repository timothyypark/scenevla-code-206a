# Drone Racer RL Training & Evaluation Scripts

This directory contains scripts for training, evaluating, and deploying RL policies for autonomous drone racing in Isaac Lab.

## Checkpoints & loading models

- **Explicit file:** `--checkpoint /abs/or/relative/path/to/agent_50000.pt` on any `play.py` / ROS play script (and for resume on `train.py`). Prefer this when multiple tasks write under the same `logs/skrl/drone_racer/` folder.
- **Latest in logs:** If you omit `--checkpoint`, play resolves the newest checkpoint under `logs/skrl/<experiment>/` for the current algorithm/framework — easy to pick up the wrong task; specify `--checkpoint` when in doubt.
- **Published pretrained:** `--use_pretrained_checkpoint` uses Isaac Lab’s published checkpoint for that task (skrl / RSL-RL), when available.
- **Your files:** Optional stable layout: drop weights in `model/checkpoints/` and point `--checkpoint` there (see `model/checkpoints/README.md`).

## Table of Contents

1. [Quick Start](#quick-start)
2. [Understanding the RL Problem](#understanding-the-rl-problem)
3. [Scripts Overview](#scripts-overview)
4. [Training a New Policy](#training-a-new-policy)
5. [Playing/Evaluating a Policy](#playingevaluating-a-policy)
6. [Creating Custom Environments](#creating-custom-environments)
7. [ROS Integration & Custom Control](#ros-integration--custom-control)
8. [Sim-to-Real: Parameter Tuning Guide](#sim-to-real-parameter-tuning-guide)
9. [Troubleshooting](#troubleshooting)

---

## Quick Start

```bash
cd isaac_drone_racer_private

# Train on default track (7 gates)
python model/skrl/train.py --task Isaac-Drone-Racer-v0 --headless --num_envs 4096

# Train on full A2RL track (11 gates, camera enabled in play mode)
python model/skrl/train.py --task Isaac-Drone-Racer-A2RL-full-v5 --headless --num_envs 4096

# Play with trained policy
python model/skrl/play.py --task Isaac-Drone-Racer-Play-v0 --num_envs 1

# Play with ROS bridge for external control
python ros_bridge/scripts/play_policy_telemetry.py --task Isaac-Drone-Racer-A2RL-full-Play-v5 --num_envs 1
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

Actions are mapped to motor angular velocities: `ω = (action + 1) / 2 * ω_max` where `ω_max = 5000 rad/s` (7-inch quad, aligned with `main_flightstack` `drone_physics`).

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
python model/skrl/train.py \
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
python model/skrl/play.py \
    --task Isaac-Drone-Racer-Play-v0 \
    --num_envs 1 \
    --checkpoint logs/skrl/drone_racer/<run>/checkpoints/agent_50000.pt
```

### `play_ros.py` — Evaluate with ROS Camera Streaming

Runs policy + publishes camera data to ROS. **Best for visualization.**

```bash
python ros_bridge/scripts/play_policy_telemetry.py \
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

### `play_flightstack.py` — main_flightstack Integration ⭐ (Recommended)

**Purpose:** Proper integration with `main_flightstack/src/control` PID controller. Includes built-in gate planning.

```bash
# Terminal 1: Run simulator with internal gate planning
python ros_bridge/launch/play_flightstack.py \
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
python model/skrl/train.py \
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
python model/skrl/play.py --task Isaac-Drone-Racer-A2RL-full-Play-v5 --num_envs 1

# CORRECT: Specify the exact checkpoint
python model/skrl/play.py \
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
python model/skrl/play.py \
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
# tasks/drone_racer/env_cfgs/my_custom_track.py

import torch
from .base_track import *  # Import base classes (adjust imports to match your file)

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
python model/skrl/train.py --task Isaac-Drone-Racer-Custom-v1 --num_envs 4096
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
cd isaac_drone_racer_private
python ros_bridge/launch/play_flightstack.py \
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
python ros_bridge/launch/play_flightstack.py \
    --task Isaac-Drone-Racer-Play-v0 \
    --num_envs 1 \
    --external-planner

# Terminal 2: PID controller
ros2 run control autonomous_control_node

# Terminal 3: Path planner (uses paths/course_1.csv)
ros2 run planning autonomous_planning_node
```

---

## Sim-to-Real: Parameter Tuning Guide

### The Fundamental Challenge

The simulation and real drone have different control architectures:

**Real Drone:**
```
PID Controller → Betaflight (inner-loop) → ESCs → Motors
                 (attitude control)
```

**Simulation (`play_flightstack.py`):**
```
PID Controller → RC-to-Motor Mixing → Direct Motor Commands
                 (no inner-loop!)
```

The key difference: **Betaflight provides an inner-loop attitude controller** that converts desired angles to motor commands. In simulation, we need to replicate this behavior in `rc_channels_to_motor_actions()`.

### What Needs Tuning

1. **RC-to-Motor Conversion (`play_flightstack.py`)**
   - Motor mixing matrix gains
   - Thrust scaling
   - Angular rate gains

2. **PID Controller (`autonomous_control_node.py`)**
   - Position PID gains (r1_KP, r1_KD, etc.)
   - Altitude PID gains (Z_KP, Z_KD)
   - Yaw rate gain (yaw_KP)

3. **Physical Parameters (should match simulation)**
   - Drone mass (~1.52 kg in simulation, homogeneous scale from five_in; see `assets/seven_in_physics.py`)
   - Allocation `arm_length` (~0.256 m — flightstack convention: horizontal moment arm ≈ `arm_length/√2`)
   - Motor characteristics (`thrust_coef`, `omega_max`, etc.)

### Simulation Physical Parameters

From `tasks/drone_racer/mdp/actions.py`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `omega_max` | 5000 rad/s | Max motor speed |
| `arm_length` | ~0.256 m | Allocation parameter (`/√2` ≈ horizontal COM–motor arm; `2 × arm_xy`) |
| `thrust_coef` | ~1.46e-6 | Thrust constant (k7 = k5·m7/m5 for same max TWR as five_in) |
| `drag_coef` | ~4.2e-9 | Yaw torque constant (2e-9 five ref × s²) |
| `mass` | ~1.52 kg | Body mass (URDF + `drone_physics`; 0.5 kg × s³) |

**Motor Command Flow:**
```
action ∈ [-1, 1]
    ↓ mapped = (action + 1) / 2
    ↓ omega_ref = omega_max × mapped
    ↓ thrust = thrust_coef × omega²
```

### Tuning Approaches

#### Approach 1: Iterative Simulation Tuning (Recommended)

Start with simple tests and gradually increase complexity:

1. **Test Hover Only**
   - Set a fixed altitude target
   - Tune Z_KP, Z_KD until stable hover
   - Expected: Drone maintains altitude ±0.5m

2. **Test Position Hold**
   - Set a fixed XY position
   - Tune r1_KP, r1_KD (X-axis) and r2_KP, r2_KD (Y-axis)
   - Expected: Drone holds position ±1m

3. **Test Waypoint Following**
   - Move between two points
   - Adjust gains for smooth transitions
   - Expected: No overshoot, no oscillation

4. **Test Gate Passing**
   - Full gate sequence
   - Fine-tune all parameters together

#### Approach 2: System Identification (Advanced)

If you have access to the real drone with logging:

1. **Collect Real Drone Data**
   - Apply step inputs (e.g., step in thrust)
   - Log motor commands and resulting motion

2. **Match Simulation Response**
   - Apply same inputs in simulation
   - Adjust `rc_channels_to_motor_actions()` gains until responses match

3. **Transfer PID Gains**
   - Once dynamics match, PID gains should transfer

#### Approach 3: Add Inner-Loop Controller (Most Accurate)

For accurate sim-to-real, add an inner-loop attitude controller:

```python
# In play_flightstack.py, replace rc_channels_to_motor_actions()

class AttitudeController:
    def __init__(self):
        # Attitude rate PID gains (tune these to match Betaflight)
        self.roll_rate_kp = 0.5
        self.pitch_rate_kp = 0.5
        self.yaw_rate_kp = 0.3
        
    def compute(self, desired_angles, current_angles, current_rates):
        # Convert desired angles to desired rates
        roll_rate_des = self.roll_rate_kp * (desired_angles[0] - current_angles[0])
        pitch_rate_des = self.pitch_rate_kp * (desired_angles[1] - current_angles[1])
        yaw_rate_des = desired_angles[2]  # Already a rate
        
        # Inner rate loop (simplified)
        roll_cmd = roll_rate_des - current_rates[0]
        pitch_cmd = pitch_rate_des - current_rates[1]
        yaw_cmd = yaw_rate_des - current_rates[2]
        
        return roll_cmd, pitch_cmd, yaw_cmd
```

### Debugging Tips

1. **Check RC Values**
   ```bash
   ros2 topic echo /mavros/rc/override
   ```
   Expected: Values near 1500 for hover, varying for movement

2. **Check Drone State**
   ```bash
   ros2 topic echo /localization_msg
   ```
   Expected: Reasonable position and velocity values

3. **Visualize in Simulation**
   - Watch the drone behavior in Isaac Lab window
   - If spinning: yaw mixing sign is wrong
   - If flipping: roll/pitch mixing signs wrong
   - If falling: thrust too low

4. **Log and Plot**
   - Add logging to `play_flightstack.py`
   - Plot commanded vs actual angles
   - Look for phase lag, overshoot, oscillation

### Quick Tuning Starting Points

For `autonomous_control_node.py`:
```python
# Conservative starting gains
self.r1_KP = 2.0   # Start low, increase if sluggish
self.r1_KD = 1.0
self.r2_KP = 2.0
self.r2_KD = 1.0
self.Z_KP = 5.0
self.Z_KD = 2.0
self.yaw_KP = 0.5
```

For `play_flightstack.py` motor mixing:
```python
# Start with lower mixing gains
roll_gain = 0.3   # Reduce from 1.0
pitch_gain = 0.3
yaw_gain = 0.2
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

**Cause:** Zero actions being sent or controller not publishing.

**Solution:** 
- Ensure `autonomous_control_node` is running and publishing to `rc/override`
- Check thrust values: `ros2 topic echo rc/override`
- Verify channel[2] (throttle) is above 1000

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

| Path | Purpose |
|------|---------|
| `model/skrl/train.py` | PPO training with skrl |
| `model/skrl/play.py` | Policy evaluation (no ROS) |
| `ros_bridge/scripts/play_policy_telemetry.py` | Policy + ROS state / camera / RC (skrl runner) |
| `ros_bridge/launch/play_ros.py` | Alternate ROS play helper (see script header) |
| `ros_bridge/launch/play_flightstack.py` | Gate planner + topics for **main_flightstack** PID testing |
| `ros_bridge/interface_node.py` | Full Isaac-in-ROS bridge for stack integration |

---

## DreamerV3 Training

In addition to PPO (via skrl), the repo supports DreamerV3 world-model RL training.

### Setup

```bash
# Import DreamerV3 dependencies (from repository root)
cd isaac_drone_racer_private
vcs import . < training.repos
```

### Training

```bash
python model/dreamer_v3/train.py --task Isaac-Drone-Racer-v0 --headless --num_envs 1
python model/dreamer_v3/play.py --task Isaac-Drone-Racer-Play-v0 --checkpoint /path/to/checkpoint.ckpt
```

DreamerV3 is more sample-efficient than PPO but trains slower per step. Prefer `--num_envs 1` (or a small count) unless you add batching in the wrapper. Configuration is in `tasks/drone_racer/agents/dreamerv3_cfg.yaml`. Play merges `params/dreamer_resolved.yaml` from the checkpoint run directory when present.

### Export Pipeline

There is no `model/export/export_dreamer_policy.py` (or top-level export helper) in this tree yet. Plan exports (JAX actor → Torch/ONNX) in your deployment repo or add a script next to your training logs as needed.

| Script | Purpose |
|--------|---------|
| `model/dreamer_v3/train.py` | DreamerV3 training with world model |
| `model/dreamer_v3/play.py` | Load checkpoint and run `embodied.Driver` eval loop |
| `model/dreamer_v3/wrapper.py` | Gymnasium → `embodied.Env` adapter |

---

## See Also

- [`tasks/drone_racer/README.md`](../tasks/drone_racer/README.md) — Environment configurations
- [`tasks/drone_racer/agents/skrl_cfg.yaml`](../tasks/drone_racer/agents/skrl_cfg.yaml) — Training hyperparameters
- [`../ros_bridge/README.md`](../ros_bridge/README.md) — `interface_node` and main_flightstack workflow
- [main_flightstack INTERFACING.md](https://github.com/openalpharesearch/main_flightstack/blob/main/src/interfaces/sim/INTERFACING.md) — authoritative sim topic contract
- [skrl Documentation](https://skrl.readthedocs.io/)
- [IsaacLab Documentation](https://isaac-sim.github.io/IsaacLab/)

