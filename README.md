![Isaac Drone Racer](media/motion_trace1.jpg)

# Isaac Drone Racer

[![IsaacSim](https://img.shields.io/badge/IsaacSim-4.5.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://docs.python.org/3/whatsnew/3.10.html)
[![License](https://img.shields.io/badge/license-BSD--3-yellow.svg)](https://opensource.org/licenses/BSD-3-Clause)

**Isaac Drone Racer** is an open-source simulation framework for autonomous drone racing, developed on top of [IsaacLab](https://github.com/isaac-sim/IsaacLab). It is designed for training reinforcement learning policies in realistic racing environments, with a focus on accurate physics and modular design.

Maintained by [Ai Robotics @ Berkeley](https://github.com/airobotics-ucberkeley).

Autonomous drone racing is an active area of research. This project builds on insights from that body of work, combining them with massively parallel simulation to train racing policies within minutes — offering a fast and flexible platform for experimentation and benchmarking.

## Features

1. **Accurate Physics Modeling** — Simulates rotor dynamics, aerodynamic drag, and power consumption to closely match real-world quadrotor behavior.
2. **Low-Level Flight Controller** — Built-in attitude and rate controllers.
3. **Manager-Based Design** — Modular architecture using IsaacLab's [manager based architecture](https://isaac-sim.github.io/IsaacLab/main/source/refs/reference_architecture/index.html#manager-based).
4. **Onboard Sensor Suite** — Includes simulated fisheye camera, IMU and collision detection.
5. **Track Generator** — Dynamically generate custom race tracks with multiple A2RL configurations.
6. **ROS 2 Bridge** — Stream camera, IMU, and state data to ROS 2 topics for integration with autonomy stacks.
7. **Multiple RL Frameworks** — Train with PPO (skrl), RSL-RL, or DreamerV3.
8. **Logger and Plotter** — Integrated tools for monitoring and visualizing flight behavior.

## Gym Environments

| ID | Track | Notes |
|----|-------|-------|
| `Isaac-Drone-Racer-v0` / `Play-v0` | 7-gate base track | Core training environment |
| `Isaac-Drone-Racer-A2RL-v1` / `Play-v1` | 10-gate A2RL | Absolute coordinates |
| `Isaac-Drone-Racer-A2RL-v2` / `Play-v2` | 5-gate origin-centered | Simpler for training |
| `Isaac-Drone-Racer-A2RL-cam-v3` / `Play-v3` | 5-gate camera variant | Camera observations |
| `Isaac-Drone-Racer-A2RL-loop-v4` / `Play-v4` | 8-gate loop | Looping track |
| `Isaac-Drone-Racer-A2RL-full-v5` / `Play-v5` | 11-gate full | Camera enabled in PLAY |

## Requirements

This framework has been tested on x64 Linux (Ubuntu 22.04).

### Prerequisites
- Workstation capable of running Isaac Sim (see [link](https://github.com/isaac-sim/IsaacSim?tab=readme-ov-file#prerequisites-and-environment-setup))
- **Python 3.10** (isaacsim 4.5.0 ships cp310 wheels only)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- [Git](https://git-scm.com/downloads) & [Git LFS](https://git-lfs.com)

## Setup

`setup.sh` creates a self-contained virtual environment (`env_isaaclab/`) with
pinned versions of Isaac Sim 4.5.0 (pip package `isaacsim==4.5.0`), IsaacLab,
PyTorch 2.7 (CUDA 12.8) and all project dependencies. No separate IsaacLab
clone is needed.

### Fresh install

```bash
git clone git@github.com:airobotics-ucberkeley/isaac_drone_racer_private.git
cd isaac_drone_racer_private
./setup.sh
source env_isaaclab/bin/activate
```

### Rebuild

Re-run the same script — it removes the old venv first:

```bash
./setup.sh
source env_isaaclab/bin/activate
```

> [!TIP]
> `setup.sh` checks that `uv` and `python3.10` are on your PATH before doing
> anything. If either is missing it will exit with a clear error message.

## Usage

### Training a Policy (PPO via skrl)

```bash
python3 scripts/rl/train.py --task Isaac-Drone-Racer-v0 --headless --num_envs 4096
```

Train on an A2RL track:
```bash
python3 scripts/rl/train.py --task Isaac-Drone-Racer-A2RL-v1 --headless --num_envs 4096
```

> [!NOTE]
> You can pass additional CLI arguments supported by the [AppLauncher](https://isaac-sim.github.io/IsaacLab/main/source/tutorials/00_sim/launch_app.html). IsaacLab supports the [Hydra Configuration System](https://isaac-sim.github.io/IsaacLab/main/source/features/hydra.html) for adjusting task parameters from CLI.
> ```bash
> python3 scripts/rl/train.py --task Isaac-Drone-Racer-v0 --headless --num_envs 4096 env.actions.control_action.use_motor_model=False
> ```

### Training with RSL-RL

```bash
python3 scripts/rl/rsl_rl/train.py --task Isaac-Drone-Racer-v0 --headless --num_envs 4096
```

### Playing Back a Trained Policy

```bash
python3 scripts/rl/play.py --task Isaac-Drone-Racer-Play-v0 --num_envs 1
```

### ROS 2 Bridge with Camera Streaming

Stream camera and state data from Isaac Sim to ROS 2:
```bash
python3 scripts/rl/play_ros_bridge.py --task Isaac-Drone-Racer-A2RL-full-Play-v5 --num_envs 1
```

Published topics:
- `/camera/image_raw` — RGB camera stream
- `/drone/state/pose`, `/drone/state/twist` — drone state
- `/drone/imu/data` — IMU data
- `/drone/state` — custom `autonomy_msgs/DroneState`

## DreamerV3 Training

The repo includes a world-model RL training pipeline based on DreamerV3, as an alternative to the PPO/skrl workflow above. DreamerV3 uses a learned world model for sample-efficient policy learning.

First, import the DreamerV3 dependencies:

```bash
vcs import . < training.repos
```

Then train:

```bash
python scripts/rl/train_dreamer.py --task Isaac-Drone-Racer-v0 --headless --num_envs 64
```

The DreamerV3 wrapper (`wrappers/dreamerv3_wrapper.py`) adapts the IsaacLab environment for the DreamerV3 agent. Configuration lives in `tasks/drone_racer/agents/dreamerv3_cfg.yaml`.

## Policy Export

After training a DreamerV3 policy, export the actor network for deployment in `main_flightstack`:

```bash
python scripts/rl/export_dreamer_policy.py \
    --checkpoint logs/dreamer/<run>/final.ckpt \
    --output exported_policy.pt
```

The export script (`scripts/rl/export_dreamer_policy.py`) converts the JAX-based DreamerV3 actor to a PyTorch module compatible with the `isaac_rl` ML policy plugin in `main_flightstack`. The exported `.pt` file can be loaded directly by `src/drone_rl_common/drone_rl_common/networks/dreamerv3_actor.py`.

## Next Steps

- [ ] **Data-driven aerodynamic model pipeline** — integrate tools for data-driven system identification, calibration and include the learned aerodynamic forces into the simulation environment.
- [ ] **Power consumption model** — incorporate a detailed power model that accounts for battery discharge based on current draw.
- [ ] **Policy learning using onboard sensors** — transition from full-state observations to onboard sensor data (camera + IMU).

## Troubleshooting

- Activate the venv before running any scripts:
```bash
source env_isaaclab/bin/activate
```
- First launch of Isaac Sim may take up to 10 minutes to load. This is normal.

## Acknowledgement

Based on [kousheekc/isaac_drone_racer](https://github.com/kousheekc/isaac_drone_racer).

- **Kaufmann, E., Bauersfeld, L., Loquercio, A., Müller, M., Koltun, V., & Scaramuzza, D.** (2023).
  *Champion-level drone racing using deep reinforcement learning*.
  [https://doi.org/10.1038/s41586-023-06419-4](https://doi.org/10.1038/s41586-023-06419-4)

- **Rudin, N., Hoeller, D., Reist, P., & Hutter, M.** (2022).
  *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning*.
  [arXiv:2109.11978](https://arxiv.org/abs/2109.11978)

- **Ferede, R., De Wagter, C., Izzo, D., & de Croon, G. C. H. E.** (2024).
  *End-to-end Reinforcement Learning for Time-Optimal Quadcopter Flight*.
  [https://doi.org/10.1109/ICRA57147.2024.10611665](https://doi.org/10.1109/ICRA57147.2024.10611665)

## License

This project is licensed under the BSD 3-Clause License — see the [LICENSE](LICENSE) file for details.

## Contributors

- [@redspry](https://github.com/redspry)
- [@timothyypark](https://github.com/timothyypark)
- [@biojeffliu](https://github.com/biojeffliu)
- [@GulatiRohan1215](https://github.com/GulatiRohan1215)
- [@georgem17636315081](https://github.com/georgem17636315081)
- [@FieldDiTian](https://github.com/FieldDiTian)

Project Link: [https://github.com/airobotics-ucberkeley/isaac_drone_racer_private](https://github.com/airobotics-ucberkeley/isaac_drone_racer_private)

If you encounter any difficulties, feel free to reach out through the Issues section.
