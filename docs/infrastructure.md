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

**Important:** Training scripts (`model/skrl/train.py`, `play.py`) import `isaaclab`, `isaaclab_tasks`, `isaaclab_rl`, etc. The README states that IsaacLab is included in the setup; `setup.sh` does **not** explicitly `pip install` a separate IsaacLab source tree. If `import isaaclab_tasks` fails after setup, install IsaacLab per [NVIDIA Isaac Lab documentation](https://isaac-sim.github.io/IsaacLab/) for your Sim version (clone + editable installs, or whatever matches `isaacsim==4.5.0`).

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
PYTHONPATH=$PWD:$PYTHONPATH python model/skrl/train.py --task Isaac-Drone-Racer-v0 --headless
```

The ROS bridge README repeats this pattern for `interface_node.py`.

## Assets and Git

- **`.gitignore`**: Ignores `env_isaaclab/`, logs, builds, and (depending on local rules) may ignore `assets/` — confirm tracked files if cloning fresh.
- **Gate USD**: `tasks/drone_racer/track_generator.py` references `assets/gate/gate.usd`. That path is **not** present in a minimal checkout of this tree; you must supply a gate USD (or change the path in code / config) or track generation will fail at runtime. Optional sources in-repo: `assets/gate/gate_enhanced.usd`, `assets/gate/gate_variant_2.usd`, `assets/gate/race_gate_mesh.glb` (copy/rename as needed).
- **5" / 7" drones**: `assets/drones/five_in/` and `assets/drones/seven_in/` (USD + URDF). The 7" stack uses homogeneous linear scale `s` (`SEVEN_IN_UNIFORM_SCALE`): mesh/colliders via `UsdFileCfg.scale`; mass/inertia via `seven_in_physics`; thrust coefficient and thrust caps scale with `m_7/m_5` so **max thrust/weight** matches five_in (`k_7 = k_5·m_7/m_5` at the same `omega_max`). Mirrored in `_sim.yaml` `drone_physics` and `ControlActionCfg`.
- **LFS**: Large meshes may use Git LFS; ensure `git lfs pull` after clone if assets are missing.

## Docker (`docker/docker-compose.isaac.yaml`)

- **Base**: NGC `isaac-sim:4.5.0`; project deps are installed at build time with **[uv](https://docs.astral.sh/uv/)** (`uv pip install --system -e .`), consistent with local tooling. BuildKit caches uv’s wheel dir (`RUN --mount=type=cache,target=/root/.cache/uv`).
- **Run**: `docker compose -f docker/docker-compose.isaac.yaml up` or `make docker-lab-up` (sets `ISAAC_RUN_DIR`, resolves **`NVIDIA_VISIBLE_DEVICES`** as `NVIDIA_VISIBLE_DEVICES` → else `CUDA_VISIBLE_DEVICES` → else `all`).
- **GPU / cluster**: Export `NVIDIA_VISIBLE_DEVICES` to the index Slurm (or you) assigned. Optional Kit hint when a single GPU is visible: `ISAACSIM_RENDERER_ARGS='--/renderer/multiGpu/enabled=false --/renderer/activeGpu=0'`.
- **GUI**: `HEADLESS=0`; on the host run `xhost +local:root` (or `+local:docker`). If X11 auth still fails, export `XAUTHORITY=$HOME/.Xauthority` and add a read-only bind mount for that file at the same path in the container.
- **Caches**: Volumes `isaac-kit-cache`, `isaac-root-cache` (`/root/.cache` — uv, Omniverse, GL shader cache, etc.), and `isaac-nv` (`/root/.nv`). Older per-purpose cache volumes were merged to reduce sprawl; remove stale `docker volume`s manually if you no longer need them.

## Continuous integration

- **`.github/workflows/pre-commit.yaml`**: Runs [pre-commit](https://pre-commit.com/) on `push` / `pull_request` to `master` (Python setup + `pre-commit/action`). Does **not** install Isaac Sim or run sim tests.

## ROS 2 (`ros_bridge/`)

- **Package**: `isaac_ros_bridge` (ament_python); depends on `rclpy`, `geometry_msgs`, `cv_bridge`, `mavros_msgs`, `idr_autonomy_msgs`, etc.
- **Messages**: Local `autonomy_msgs`-style tree under `ros_bridge/autonomy_msgs/`; README notes fallback to external `autonomy_msgs` if packaged.
- **Launch**: `ros_bridge/launch/isaac_ros_bridge.launch.py`.
- **Standalone scripts**: `ros_bridge/scripts/` — skrl **policy play + ROS** (`play_*.py`); **ROS-only** diagnostic (`verify_telemetry.py`). `ros_bridge/launch/` — `play_flightstack.py`, `play_ros.py`, `isaac_ros_bridge.launch.py`. `ros_bridge/sitl.py` — Betaflight SITL → `/rc/motor_actions` (optional; not in `setup.py` entry points).

## Version documentation drift

- Keep **README badges**, **Makefile** `ISAACSIM_VERSION`, and **setup.sh** on the same Isaac Sim major/minor (currently **4.5.0**). If you upgrade Sim, update all three consistently.

## Logs and artifacts

Training/play write under `logs/skrl/` (gitignored). Checkpoints and optional local drops are documented in [`../model/checkpoints/README.md`](../model/checkpoints/README.md) and [`../model/README.md`](../model/README.md) (repo-root `.pretrained_checkpoints/` remains gitignored if used).
