# Drone Racer Environment Configurations

This directory contains various environment configurations for the drone racing task in IsaacLab. Each configuration file defines a unique track layout, robot spawn position, and simulation settings.

## Quick Reference

| Task ID | Config File | Gates | Track Style | Camera in PLAY |
|---------|-------------|-------|-------------|----------------|
| `Isaac-Drone-Racer-v0` | `base_track.py` | 7 | Default test track | ❌ |
| `Isaac-Drone-Racer-A2RL-v1` | `a2rl_v1_absolute_coords.py` | 10 | A2RL absolute coords | ❌ |
| `Isaac-Drone-Racer-A2RL-v2` | `a2rl_v2_origin_centered_5gate.py` | 5 | Origin-centered | ❌ |
| `Isaac-Drone-Racer-A2RL-cam-v3` | `a2rl_v3_camera_5gate.py` | 5 | Origin-centered | ❌ |
| `Isaac-Drone-Racer-A2RL-loop-v4` | `a2rl_v4_loop_8gate.py` | 8 | Loop track | ❌ |
| `Isaac-Drone-Racer-A2RL-full-v5` | `a2rl_v5_full_11gate.py` | 11 | Full A2RL track | ✅ |

---

## Configuration Files

### 1. `base_track.py` — Default Test Track

**Gym IDs:**
- Training: `Isaac-Drone-Racer-v0`
- Evaluation: `Isaac-Drone-Racer-Play-v0`

**Description:**
Basic 7-gate test track for initial development and testing. Gates use absolute world coordinates.

**Track Layout:**
- 7 gates at various positions including elevated gates (z > 0)
- Robot spawn: Near origin (randomized during training)

**Key Features:**
- IMU and camera **disabled** in both training and play modes
- Push robot disturbance events enabled during training

---

### 2. `a2rl_v1_absolute_coords.py` — A2RL Track (Absolute Coordinates)

**Gym IDs:**
- Training: `Isaac-Drone-Racer-A2RL-v1`
- Evaluation: `Isaac-Drone-Racer-A2RL-Play-v1`

**Description:**
10-gate track based on A2RL (Autonomous Racing Research Lab) layout using absolute world coordinates.

**Track Layout:**
- 10 gates with A2RL-style positioning
- Robot spawn: `(10.0, 34.0, 0.0)` — absolute position
- Gate yaw transformation: `yaw - π/2`

**Key Features:**
- Larger track area (gates span roughly 6m to 21m in X/Y)
- More challenging gate orientations

---

### 3. `a2rl_v2_origin_centered_5gate.py` — Origin-Centered 5-Gate Track

**Gym IDs:**
- Training: `Isaac-Drone-Racer-A2RL-v2`
- Evaluation: `Isaac-Drone-Racer-A2RL-Play-v2`

**Description:**
Simplified 5-gate track with positions centered around the origin. Good for initial training.

**Track Layout:**
- 5 gates (subset of full A2RL track)
- Robot spawn: `(0.0, 0.0, 0.0)` — origin
- Gate positions offset by `(init_x=10, init_y=34)` to center around origin
- Gate yaw transformation: `yaw + π/2`

**Key Features:**
- Easier track for training convergence
- Compact layout near origin

---

### 4. `a2rl_v3_camera_5gate.py` — Camera-Ready 5-Gate Track

**Gym IDs:**
- Training: `Isaac-Drone-Racer-A2RL-cam-v3`
- Evaluation: `Isaac-Drone-Racer-A2RL-cam-Play-v3`

**Description:**
Same 5-gate origin-centered track as v2. Originally intended for camera-based experiments (note: camera is still disabled in PLAY config by default).

**Track Layout:**
- Identical to `a2rl_v2_origin_centered_5gate.py`

---

### 5. `a2rl_v4_loop_8gate.py` — 8-Gate Loop Track

**Gym IDs:**
- Training: `Isaac-Drone-Racer-A2RL-loop-v4`
- Evaluation: `Isaac-Drone-Racer-A2RL-loop-Play-v4`

**Description:**
8-gate track designed for loop-style racing with return path.

**Track Layout:**
- 8 gates in a looping configuration
- Robot spawn: `(0.0, 0.0, 0.0)` — origin
- Origin-centered coordinates

**Key Features:**
- Balanced track for continuous laps
- Removed some challenging gates from full track

---

### 6. `a2rl_v5_full_11gate.py` — Full A2RL Track (with Camera) ⭐

**Gym IDs:**
- Training: `Isaac-Drone-Racer-A2RL-full-v5`
- Evaluation: `Isaac-Drone-Racer-A2RL-full-Play-v5`

**Description:**
Complete 11-gate A2RL track with all features enabled. This is the **only configuration where the tiled camera is enabled in PLAY mode**.

**Track Layout:**
- 11 gates (includes gate 7 & 8 as a bidirectional pass)
- Robot spawn: `(0.0, 0.0, 0.0)` — origin
- Most comprehensive track layout

**Key Features:**
- **Camera and IMU enabled in PLAY mode** — use this for camera streaming via ROS
- Includes all gates from A2RL track
- Best for final evaluation and demonstration

---

## Usage

### Training

```bash
cd isaac_drone_racer

# Train on default track
python drone_racer/training/skrl/train.py --task Isaac-Drone-Racer-v0 --headless --num_envs 4096

# Train on 5-gate origin-centered track
python drone_racer/training/skrl/train.py --task Isaac-Drone-Racer-A2RL-v2 --headless --num_envs 4096

# Train on full track
python drone_racer/training/skrl/train.py --task Isaac-Drone-Racer-A2RL-full-v5 --headless --num_envs 4096

# Train with custom settings
python drone_racer/training/skrl/train.py \
    --task Isaac-Drone-Racer-A2RL-v2 \
    --headless \
    --num_envs 2048 \
    --max_iterations 10000 \
    --seed 42
```

### Evaluation / Play

```bash
cd isaac_drone_racer

# Play with default track (uses latest checkpoint automatically)
python drone_racer/training/skrl/play.py --task Isaac-Drone-Racer-Play-v0 --num_envs 1

# Play with full track (camera enabled)
python drone_racer/training/skrl/play.py --task Isaac-Drone-Racer-A2RL-full-Play-v5 --num_envs 1

# Play with specific checkpoint
python drone_racer/training/skrl/play.py \
    --task Isaac-Drone-Racer-A2RL-Play-v2 \
    --checkpoint logs/skrl/drone_racer/2025-xx-xx_xx-xx-xx_ppo_torch/checkpoints/agent_50000.pt \
    --num_envs 1

# Play with ROS bridge (for camera streaming)
python drone_racer/ros/scripts/play_policy_telemetry.py --task Isaac-Drone-Racer-A2RL-full-Play-v5 --num_envs 1

# Record video during play
python drone_racer/training/skrl/play.py --task Isaac-Drone-Racer-Play-v0 --video --video_length 500
```

### Real-time Playback

```bash
python drone_racer/training/skrl/play.py --task Isaac-Drone-Racer-Play-v0 --real-time
```

---

## Train vs Play Configurations

Each config file defines **two** environment classes:

| Class | Purpose | Key Differences |
|-------|---------|-----------------|
| `DroneRacerEnvCfg` | Training | Random start positions, push disturbances enabled, no camera |
| `DroneRacerEnvCfg_PLAY` | Evaluation | Fixed start, no disturbances, camera enabled in v5 only |

### Sensors Availability

| Sensor | Training (all configs) | PLAY (v0-v4) | PLAY (v5) |
|--------|------------------------|--------------|-----------|
| IMU | ❌ Disabled | ❌ Disabled | ✅ Enabled |
| Tiled Camera | ❌ Disabled | ❌ Disabled | ✅ Enabled |
| Contact Sensor | ✅ Enabled | ✅ Enabled | ✅ Enabled |

---

## Important Notes

### Using Camera Data

If you need camera data (e.g., for `play_ros.py` camera streaming), you must use:
```bash
--task Isaac-Drone-Racer-A2RL-full-Play-v5
```

Other PLAY tasks disable the camera to improve simulation performance.

### Checkpoint Compatibility

Checkpoints are generally compatible across different track configurations **if the observation and action spaces match**. However, performance may vary due to different track layouts.

### Environment Parameters

All configurations share these common parameters:
- Physics timestep: `1/400` seconds (400 Hz)
- Decimation: 4 (policy runs at 100 Hz)
- Episode length: 20 seconds
- Default num_envs: 4096

---

## File Structure

```
drone_racer/
├── envs/
│   ├── __init__.py                # Gym environment registration
│   ├── README.md                  # This file
│   ├── base_track.py              # v0: Default test track
│   ├── a2rl_v1_absolute_coords.py         # v1: A2RL absolute coords
│   ├── a2rl_v2_origin_centered_5gate.py   # v2: Origin-centered 5-gate
│   ├── a2rl_v3_camera_5gate.py    # v3: Camera-ready 5-gate
│   ├── a2rl_v4_loop_8gate.py      # v4: 8-gate loop track
│   ├── a2rl_v5_full_11gate.py     # v5: Full 11-gate track
│   └── agents/
│       └── skrl_cfg.yaml          # skrl training hyperparameters
├── mdp/                           # MDP components (rewards, observations, etc.)
└── tracks/
    └── track_generator.py         # Track/gate generation utilities
```

