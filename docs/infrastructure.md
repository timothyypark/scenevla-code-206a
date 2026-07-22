# Infrastructure — Isaac Drone Racer

How the repo is installed, built, run in CI, and integrated with ROS 2 and assets.

## Runtime requirements

- **OS**: Linux x64 (Ubuntu 22.04 tested per README); Windows mentioned as possible.
- **Python**: 3.11 (uv-managed CPython, provisioned by `setup.sh`).
- **GPU / Isaac Sim**: Workstation meeting [Isaac Sim prerequisites](https://github.com/isaac-sim/IsaacSim).
- **Tooling**: `uv`, Git, Git LFS (for mesh assets where used).

## Virtual environment (`setup.sh`)

From the repo root:

```bash
./setup.sh
source vendor/env_isaaclab5/bin/activate
```

The script:

1. Removes any existing `vendor/env_isaaclab5/` (keep it with `KEEP_VENV=1`).
2. Creates a Python 3.11 venv (uv-managed CPython) at `vendor/env_isaaclab5/`.
3. Installs PyTorch 2.7.0 + torchvision (CUDA 12.8 wheel index).
4. Installs `isaacsim[all,extscache]==5.1.0` from NVIDIA’s extra index.
5. Clones IsaacLab v2.3.1 into `vendor/IsaacLab/` and installs `isaaclab`, `isaaclab_assets`, `isaaclab_rl`, `isaaclab_tasks` editable.
6. Installs `skrl==1.4.3` + `rsl-rl-lib`, then `uv pip install -e .` for this package.

## Python packaging

- **`pyproject.toml`**: Project metadata and dependencies (numpy, gymnasium, skrl, hydra, h5py, matplotlib, …). Does **not** list `isaaclab` wheels explicitly — Sim/Lab resolution is environment-specific.
- **`setup.py`**: Package name `isaac_drone_racer`, packages = the single `drone_racer` package, console entry point for the ROS bridge node.
- **`extension.toml`**: Used when packaging as an Isaac Lab extension; declares dependency placeholders on `isaaclab`, `isaaclab_tasks`, `isaaclab_rl`, `isaaclab_mimic`, `isaaclab_assets`.

## PYTHONPATH and imports

The `drone_racer` package is editable-installed by `setup.sh`; alternatively put the **repository root** on `PYTHONPATH` so `drone_racer` resolves as a top-level package.

Example:

```bash
cd /path/to/isaac_drone_racer_private
source vendor/env_isaaclab5/bin/activate
PYTHONPATH=$PWD:$PYTHONPATH python drone_racer/rl/skrl/train.py --task Isaac-Drone-Racer-v0 --headless
```

The ROS bridge README repeats this pattern for `interface_node.py`.

## Assets and Git

- **`.gitignore`**: Ignores `vendor/` (IsaacLab checkout + venv), logs/outputs, builds, and generated drone-family USDs (`drone_racer/assets/drones/family/`); `checkpoints/.gitignore` keeps `.pt` weights local while tracked `.npz` warm starts ship.
- **Gate USD**: `drone_racer/tracks/track_generator.py` defaults to `drone_racer/assets/gate/gate.usd` (present in this tree, resolved against the `drone_racer` package directory). Track YAMLs may override via `gate_usd_path`; see `drone_racer/assets/assets.md` for the shipped gate assets.
- **5" / 7" drones**: `drone_racer/assets/drones/five_in/` and `drone_racer/assets/drones/seven_in/` (USD + URDF). The 7" stack uses homogeneous linear scale `s` (`SEVEN_IN_UNIFORM_SCALE`): mesh/colliders via `UsdFileCfg.scale`; mass/inertia via `seven_in_physics`; thrust coefficient and thrust caps scale with `m_7/m_5` so **max thrust/weight** matches five_in (`k_7 = k_5·m_7/m_5` at the same `omega_max`). Mirrored in `_sim.yaml` `drone_physics` and `ControlActionCfg`.
- **LFS**: Large meshes may use Git LFS; ensure `git lfs pull` after clone if assets are missing.

## Docker (`docker/docker-compose.isaac.yaml`)

- **Base**: NGC `isaac-sim:4.5.0`; project deps are installed at build time with **[uv](https://docs.astral.sh/uv/)** (`uv pip install --system -e .`), consistent with local tooling. BuildKit caches uv’s wheel dir (`RUN --mount=type=cache,target=/root/.cache/uv`).
- **Run**: `docker compose -f docker/docker-compose.isaac.yaml up` or `make docker-lab-up` (sets `ISAAC_RUN_DIR`, resolves **`NVIDIA_VISIBLE_DEVICES`** as `NVIDIA_VISIBLE_DEVICES` → else `CUDA_VISIBLE_DEVICES` → else `all`).
- **GPU / cluster**: Export `NVIDIA_VISIBLE_DEVICES` to the index Slurm (or you) assigned. Optional Kit hint when a single GPU is visible: `ISAACSIM_RENDERER_ARGS='--/renderer/multiGpu/enabled=false --/renderer/activeGpu=0'`.
- **GUI**: `HEADLESS=0`; on the host run `xhost +local:root` (or `+local:docker`). If X11 auth still fails, export `XAUTHORITY=$HOME/.Xauthority` and add a read-only bind mount for that file at the same path in the container.
- **Caches**: Volumes `isaac-kit-cache`, `isaac-root-cache` (`/root/.cache` — uv, Omniverse, GL shader cache, etc.), and `isaac-nv` (`/root/.nv`). Older per-purpose cache volumes were merged to reduce sprawl; remove stale `docker volume`s manually if you no longer need them.

## Continuous integration

- **`.github/workflows/pre-commit.yaml`**: Runs [pre-commit](https://pre-commit.com/) on `push` / `pull_request` to `master` (Python setup + `pre-commit/action`). Does **not** install Isaac Sim or run sim tests.

## ROS 2 (`drone_racer/ros/`)

- **Package**: `isaac_ros_bridge` (ament_python); depends on `rclpy`, `geometry_msgs`, `cv_bridge`, `mavros_msgs`, `idr_autonomy_msgs`, etc.
- **Messages**: Local `autonomy_msgs`-style tree under `drone_racer/ros/autonomy_msgs/`; README notes fallback to external `autonomy_msgs` if packaged.
- **Launch**: `drone_racer/ros/launch/isaac_ros_bridge.launch.py`.
- **Standalone scripts**: `drone_racer/ros/scripts/` — skrl **policy play + ROS** (`play_*.py`); **ROS-only** diagnostic (`verify_telemetry.py`). `drone_racer/ros/launch/` — `play_flightstack.py`, `play_ros.py`, `isaac_ros_bridge.launch.py`. `drone_racer/ros/sitl.py` — Betaflight SITL → `/rc/motor_actions` (optional; not in `setup.py` entry points).

## Version documentation drift

- Keep **README badges** and **setup.sh** on the same Isaac Sim major/minor (currently **5.1.0**; the Docker image still tracks the 4.5 base). If you upgrade Sim, update them consistently.

## Logs and artifacts

Training/play write under `logs/skrl/` (gitignored). Checkpoints and optional local drops are documented in [`../checkpoints/README.md`](../checkpoints/README.md) and [`../drone_racer/rl/README.md`](../drone_racer/rl/README.md) (repo-root `.pretrained_checkpoints/` remains gitignored if used).
