# Infrastructure — Isaac Drone Racer

How the repo is installed, built, run in CI, and integrated with ROS 2 and assets.

## Runtime requirements

- **OS**: Linux x64 (Ubuntu 22.04 tested per README); Windows mentioned as possible.
- **Python**: 3.10 (pinned in tooling; `setup.sh` uses `python3.10`).
- **GPU / Isaac Sim**: Workstation meeting [Isaac Sim prerequisites](https://github.com/isaac-sim/IsaacSim).
- **Tooling**: `uv`, Git, Git LFS (for mesh assets where used).

## Virtual environment (`setup.sh`)

From the repo root:

```bash
./setup.sh
source env_isaaclab/bin/activate
```

The script:

1. Removes any existing `env_isaaclab/`.
2. Creates a 3.10 venv with `uv venv --seed`.
3. Installs `isaacsim[all,extscache]==4.5.0` from NVIDIA’s extra index.
4. Installs PyTorch 2.7 + torchvision (CUDA 12.8 wheel index).
5. Runs `uv pip install -e .` for this package.

**Important:** Training scripts (`scripts/rl/train.py`, `play.py`) import `isaaclab`, `isaaclab_tasks`, `isaaclab_rl`, etc. The README states that IsaacLab is included in the setup; `setup.sh` does **not** explicitly `pip install` a separate IsaacLab source tree. If `import isaaclab_tasks` fails after setup, install IsaacLab per [NVIDIA Isaac Lab documentation](https://isaac-sim.github.io/IsaacLab/) for your Sim version (clone + editable installs, or whatever matches `isaacsim==4.5.0`).

## Python packaging

- **`pyproject.toml`**: Project metadata and dependencies (numpy, gymnasium, skrl, hydra, h5py, matplotlib, …). Does **not** list `isaaclab` wheels explicitly — Sim/Lab resolution is environment-specific.
- **`setup.py`**: Package name `isaac_drone_racer`, `find_packages()`, console entry point for the ROS bridge node.
- **`extension.toml`**: Used when packaging as an Isaac Lab extension; declares dependency placeholders on `isaaclab`, `isaaclab_tasks`, `isaaclab_rl`, `isaaclab_mimic`, `isaaclab_assets`.

## PYTHONPATH and imports

Scripts expect the **repository root** on `PYTHONPATH` so that `tasks`, `assets`, `dynamics`, and `utils` resolve as top-level packages (same style as many Isaac Lab task extensions).

Example:

```bash
cd /path/to/isaac_drone_racer_private
source env_isaaclab/bin/activate
PYTHONPATH=$PWD:$PYTHONPATH python scripts/rl/train.py --task Isaac-Drone-Racer-v0 --headless
```

The ROS bridge README repeats this pattern for `interface_node.py`.

## Assets and Git

- **`.gitignore`**: Ignores `env_isaaclab/`, logs, builds, and (depending on local rules) may ignore `assets/` — confirm tracked files if cloning fresh.
- **Gate USD**: `tasks/drone_racer/track_generator.py` references `assets/gate/gate.usd`. That path is **not** present in a minimal checkout of this tree; you must supply a gate USD (or change the path in code / config) or track generation will fail at runtime.
- **5" drone**: URDF and meshes under `assets/5_in_drone/`; `five_in_drone.py` wires `ArticulationCfg`.
- **LFS**: Large meshes may use Git LFS; ensure `git lfs pull` after clone if assets are missing.

## Continuous integration

- **`.github/workflows/pre-commit.yaml`**: Runs [pre-commit](https://pre-commit.com/) on `push` / `pull_request` to `master` (Python setup + `pre-commit/action`). Does **not** install Isaac Sim or run sim tests.

## ROS 2 (`ros_bridge/`)

- **Package**: `isaac_ros_bridge` (ament_python); depends on `rclpy`, `geometry_msgs`, `cv_bridge`, `mavros_msgs`, `idr_autonomy_msgs`, etc.
- **Messages**: Local `autonomy_msgs`-style tree under `ros_bridge/autonomy_msgs/`; README notes fallback to external `autonomy_msgs` if packaged.
- **Launch**: `ros_bridge/launch/isaac_ros_bridge.launch.py`.
- **Standalone scripts**: `verify_telemetry.py`, `play_ros.py`, `play_flightstack.py`; `sitl.py` — Betaflight SITL → `/rc/motor_actions` bridge (optional; not wired into `setup.py` entry points).

## Version documentation drift

- README badge text references Isaac Sim **5.1.0** while `setup.sh` pins **`isaacsim==4.5.0`**. Treat `setup.sh` as the source of truth unless the project is upgraded consistently (badges, classifiers in `setup.py`, and docs should match).

## Logs and artifacts

Training/play write under `logs/skrl/` (gitignored). Pre-trained checkpoint path is documented in play/ROS README (`.pretrained_checkpoints/` ignored).
