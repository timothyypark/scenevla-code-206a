############################################################################################################
#                        ISAAC DRONE RACER — Makefile                                                      #
############################################################################################################
#
# Full setup, training, evaluation, and sim launch from a single Makefile.
#
# Quick start:
#   make setup          # one-time: create venv, install isaacsim + torch + isaaclab + project
#   make train          # train PPO policy (headless, 4096 envs)
#   make play           # evaluate trained policy (1 env, GUI)
#   make sim-headless   # Isaac + ROS 2 bridge (sources ROS_SETUP, PYTHONPATH; optional flightstack install)
#   make sim            # same with GUI (no --headless)
#
# Prerequisites:
#   - Ubuntu 22.04, Python 3.10, NVIDIA GPU (CUDA 12+)
#   - uv (curl -LsSf https://astral.sh/uv/install.sh | sh)
#
############################################################################################################

SHELL := /bin/bash
.ONESHELL:
.SHELLFLAGS := -c

VENV_DIR     := env_isaaclab5
VENV_PYTHON  := $(VENV_DIR)/bin/python
VENV_PIP     := $(VENV_DIR)/bin/pip
VENV_ACTIVATE := source $(VENV_DIR)/bin/activate

# Isaac Sim / IsaacLab versions
ISAACSIM_VERSION := 5.1.0
TORCH_VERSION    := 2.7.0
TORCH_VISION     := 0.22.0
CUDA_TAG         := cu128

# Training defaults
TASK         ?= Isaac-Drone-Racer-A2RL-full-v5
PLAY_TASK    ?= Isaac-Drone-Racer-A2RL-full-Play-v5
NUM_ENVS     ?= 4096
PLAY_ENVS    ?= 1
CHECKPOINT   ?=
RENDERER     ?= RayTracedLighting

# ROS bridge defaults
GO_DELAY     ?= 10
BRIDGE_TASK  ?= $(PLAY_TASK)
BRIDGE_ENVS  ?= 1

# Flightstack workspace (sibling directory)
FLIGHTSTACK_DIR ?= ../main_flightstack
# ROS 2 pairing for Isaac Sim 5.1 (extension: isaacsim.ros2.bridge):
#   * Humble on Ubuntu 22.04 (this box) / Jazzy on 24.04. Iron is EOL and
#     NOT supported by the 5.1 bridge — never pair /opt/ros/iron.
#   * Do NOT source ROS_SETUP into the sim venv's shell: system Humble's
#     rclpy is built for CPython 3.10 and cannot import in the py3.11 venv.
#     Isaac Sim 5.1 bundles its own Humble (py3.11 rclpy) that loads when no
#     system ROS is sourced. ROS_SETUP below is for EXTERNAL nodes only
#     (flightstack, isaac_ros_bridge_node) in a separate shell; DDS bridges.
ROS_SETUP       ?= /opt/ros/humble/setup.bash
# After humble, source flightstack install when present (autonomy_msgs, isaac_sim_bridge, etc.)
SOURCE_FLIGHTSTACK_WS ?= 1

# Timestamped run dir: output/<datetime>/{logs,wandb,checkpoints,videos,evals,data}
RUN_DIR         ?= output/$(shell date +%Y-%m-%d_%H-%M-%S)
ROS2_WS         ?= $(abspath ../ros2_ws)
ROS2_REPOS      ?= $(CURDIR)/ros2.repos
HEADLESS        ?= 1
DOCKER_COMPOSE  := docker compose -f docker/docker-compose.isaac.yaml

############################################################################################################
# Help
############################################################################################################

## Show all targets
.PHONY: help
help:
	@echo "════════════════════════════════════════════════════════════"
	@echo "  Isaac Drone Racer — Makefile"
	@echo "════════════════════════════════════════════════════════════"
	@echo ""
	@echo "Setup:"
	@echo "  make setup              Full first-time setup (venv + all deps)"
	@echo "  make setup-venv         Create venv only"
	@echo "  make setup-isaacsim     Install Isaac Sim into venv"
	@echo "  make setup-torch        Install PyTorch into venv"
	@echo "  make setup-project      Install this project (editable) into venv"
	@echo "  make setup-dreamerv3    Import DreamerV3 via VCS"
	@echo "  make check              Verify installation"
	@echo ""
	@echo "Training:"
	@echo "  make train              Train PPO (TASK=$(TASK), NUM_ENVS=$(NUM_ENVS))"
	@echo "  make train-dreamer      Train DreamerV3 (TASK=$(TASK))"
	@echo "  make play-dreamer       Play DreamerV3 (CHECKPOINT=..., PLAY_TASK=$(PLAY_TASK))"
	@echo "  make play               Evaluate policy (PLAY_TASK=$(PLAY_TASK))"
	@echo "  make export             (placeholder — no exporter script in-repo)"
	@echo ""
	@echo "Simulation:"
	@echo "  make sim                Isaac + ROS bridge (GUI; sources ROS_SETUP + PYTHONPATH)"
	@echo "  make sim-headless       Same, headless (default stack for servers)"
	@echo "  ROS_SETUP=$(ROS_SETUP)   FLIGHTSTACK_DIR=$(FLIGHTSTACK_DIR)"
	@echo ""
	@echo "Full stack (build flightstack first: cd ../main_flightstack && make build-local):"
	@echo "  make stack-sim          tmuxp: Isaac + isaac_sim_bridge + sim.launch (from flightstack)"
	@echo "  make stack-sim-print    Same flow, print commands (--no-tmux)"
	@echo "  make fly                Alias for stack-sim (tmuxp full loop)"
	@echo "  make fly-no-record      Same as fly (rosbag: see record_sim_bag.sh in flightstack)"
	@echo ""
	@echo "Maintenance:"
	@echo "  make test               Run unit tests (skips Isaac-only tests if no isaaclab)"
	@echo "  make smoke-makefile     Dry-run all Makefile targets + help (no Isaac)"
	@echo "  make lint               Run pre-commit linters"
	@echo "  make clean              Remove training logs + outputs"
	@echo "  make clean-venv         Remove venv"
	@echo "  make purge              Remove everything (venv + logs + external)"
	@echo ""
	@echo "Tracking (W&B + HF):"
	@echo "  make setup-tracking     pip install .[tracking] (wandb, huggingface_hub, dotenv)"
	@echo "  Copy .env.example -> .env and set WANDB_* / HF_* (see file)"
	@echo ""
	@echo "ROS 2 unified workspace (vcs import + colcon):"
	@echo "  make vcs / ros2-import  vcs import \$$ROS2_REPOS into ROS2_WS/src (main_flightstack)"
	@echo "  make ros2-symlink-bridge  ln -s this repo's ros_bridge into ROS2_WS/src"
	@echo "  make ros2-import-stack-deps  vcs import main_flightstack/repos/minimal.repos (docs)"
	@echo "  make ros2-build         colcon build --symlink-install in ROS2_WS"
	@echo ""
	@echo "Docker (NVIDIA Isaac Sim base + bind-mount repo):"
	@echo "  make install-docker-nvidia  Host: Docker Engine + NVIDIA Container Toolkit (sudo, Ubuntu)"
	@echo "  make docker-gpu-check   nvidia-smi in a CUDA image (verifies --gpus all works)"
	@echo "  make docker-lab-build   docker compose build (ROS2=1 for ROS in image)"
	@echo "  make docker-lab-up      compose up (GPU; NVIDIA_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES; uv caches)"
	@echo "  make docker-lab-down    compose down"
	@echo ""
	@echo "Override defaults:  make train TASK=Isaac-Drone-Racer-v0 NUM_ENVS=512"
	@echo "Run dir:             make sim RUN_DIR=output/manual_run"
	@echo "Sim + ROS only:      make sim-headless SOURCE_FLIGHTSTACK_WS=0   # skip main_flightstack install"

############################################################################################################
# Setup
############################################################################################################

## Full first-time setup: venv + isaacsim + torch + isaaclab + project
.PHONY: setup
setup: setup-venv setup-isaacsim setup-torch setup-project
	@echo ""
	@echo "════════════════════════════════════════════════════════════"
	@echo "  Setup complete. Activate with:  source $(VENV_DIR)/bin/activate"
	@echo "════════════════════════════════════════════════════════════"

## Create Python 3.10 venv (installs uv if needed)
.PHONY: setup-venv
setup-venv:
	@if ! command -v uv &> /dev/null; then \
		echo "Installing uv..."; \
		curl -LsSf https://astral.sh/uv/install.sh | sh; \
		export PATH="$$HOME/.cargo/bin:$$PATH"; \
	fi
	@if [ ! -d "$(VENV_DIR)" ]; then \
		echo "Creating venv at $(VENV_DIR)..."; \
		uv venv --python 3.10 --seed "$(VENV_DIR)"; \
	else \
		echo "Venv $(VENV_DIR) already exists."; \
	fi

## Install Isaac Sim (pip) into venv
.PHONY: setup-isaacsim
setup-isaacsim: setup-venv
	$(VENV_ACTIVATE) && \
	pip install --upgrade pip && \
	uv pip install 'isaacsim[all,extscache]==$(ISAACSIM_VERSION)' \
		--extra-index-url https://pypi.nvidia.com
	@echo "Isaac Sim $(ISAACSIM_VERSION) installed."

## Install PyTorch (CUDA) into venv
.PHONY: setup-torch
setup-torch: setup-venv
	$(VENV_ACTIVATE) && \
	uv pip install torch==$(TORCH_VERSION) torchvision==$(TORCH_VISION) \
		--index-url https://download.pytorch.org/whl/$(CUDA_TAG)
	@echo "PyTorch $(TORCH_VERSION) ($(CUDA_TAG)) installed."

## Install this project (editable) into venv
.PHONY: setup-project
setup-project: setup-venv
	$(VENV_ACTIVATE) && uv pip install -e .
	@echo "isaac-drone-racer installed (editable)."

## Optional W&B + Hugging Face Hub + python-dotenv
.PHONY: setup-tracking
setup-tracking: setup-venv
	$(VENV_ACTIVATE) && uv pip install -e ".[tracking]"
	@echo "Tracking extras installed."

## Import DreamerV3 via VCS
.PHONY: setup-dreamerv3
setup-dreamerv3:
	@if [ ! -f training.repos ]; then \
		echo "ERROR: training.repos not found."; exit 1; \
	fi
	@if command -v vcs &> /dev/null; then \
		vcs import . < training.repos; \
	else \
		echo "vcstool not found. Install: pip install vcstool"; exit 1; \
	fi
	@echo "DreamerV3 imported to external/dreamerv3/"

## Verify installation works
.PHONY: check
check:
	@echo "Checking installation..."
	@$(VENV_ACTIVATE) && python -c "import isaaclab; print(f'  isaaclab: {isaaclab.__file__}')" && \
	$(VENV_ACTIVATE) && python -c "import torch; print(f'  torch: {torch.__version__} cuda={torch.cuda.is_available()}')" && \
	$(VENV_ACTIVATE) && python -c "import skrl; print(f'  skrl: {skrl.__version__}')" && \
	$(VENV_ACTIVATE) && python -c "import isaac_drone_racer; print('  project: OK')" && \
	echo "All checks passed."

############################################################################################################
# Training
############################################################################################################

## Train PPO policy (headless by default)
.PHONY: train
train:
	@mkdir -p $(RUN_DIR)/{logs,wandb,checkpoints,videos,evals,data}
	$(VENV_ACTIVATE) && \
	export ISAAC_RUN_DIR="$(CURDIR)/$(RUN_DIR)" WANDB_DIR="$(CURDIR)/$(RUN_DIR)/wandb" && \
	python model/skrl/train.py \
		--task $(TASK) \
		--headless \
		--num_envs $(NUM_ENVS) \
		$(if $(CHECKPOINT),--checkpoint $(CHECKPOINT),) \
		$(ARGS)

## Train DreamerV3 policy
.PHONY: train-dreamer
train-dreamer:
	@mkdir -p $(RUN_DIR)/{logs,wandb,checkpoints,videos,evals,data}
	$(VENV_ACTIVATE) && \
	export ISAAC_RUN_DIR="$(CURDIR)/$(RUN_DIR)" WANDB_DIR="$(CURDIR)/$(RUN_DIR)/wandb" && \
	python model/dreamer_v3/train.py \
		--task $(TASK) \
		--headless \
		--num_envs $(NUM_ENVS) \
		$(ARGS)

## Play DreamerV3 checkpoint (needs CHECKPOINT=path)
.PHONY: play-dreamer
play-dreamer:
	@mkdir -p $(RUN_DIR)/{logs,wandb,checkpoints,videos,evals,data}
	$(VENV_ACTIVATE) && \
	export ISAAC_RUN_DIR="$(CURDIR)/$(RUN_DIR)" WANDB_DIR="$(CURDIR)/$(RUN_DIR)/wandb" && \
	python model/dreamer_v3/play.py \
		--task $(PLAY_TASK) \
		--num_envs $(PLAY_ENVS) \
		--checkpoint $(CHECKPOINT) \
		$(ARGS)

## Evaluate / play trained policy (GUI)
.PHONY: play
play:
	@mkdir -p $(RUN_DIR)/{logs,wandb,checkpoints,videos,evals,data}
	$(VENV_ACTIVATE) && \
	export ISAAC_RUN_DIR="$(CURDIR)/$(RUN_DIR)" WANDB_DIR="$(CURDIR)/$(RUN_DIR)/wandb" && \
	python model/skrl/play.py \
		--task $(PLAY_TASK) \
		--num_envs $(PLAY_ENVS) \
		$(if $(CHECKPOINT),--checkpoint $(CHECKPOINT),) \
		$(ARGS)

## Export DreamerV3 policy (no exporter script in-repo; placeholder)
.PHONY: export
export:
	@echo "No DreamerV3 export script ships in this repository yet."
	@echo "Add your own JAX→Torch/ONNX exporter or use your flight stack’s tooling."
	@exit 1

############################################################################################################
# Simulation — Isaac Sim with ROS bridge
############################################################################################################

# Single recipe body: ROS + optional flightstack ws + venv + bridge (SIM_HEADLESS_FLAG empty or --headless)
define _sim_ros_bridge
	@if [ ! -f "$(ROS_SETUP)" ]; then \
		echo "ERROR: ROS_SETUP not found: $(ROS_SETUP)"; \
		echo "  Install ROS 2 Humble or set ROS_SETUP=/opt/ros/<distro>/setup.bash"; \
		exit 1; \
	fi
	@mkdir -p $(RUN_DIR)/{logs,wandb,checkpoints,videos,evals,data}
	@echo "Launching Isaac Sim with ROS 2 bridge..."
	@echo "  ROS:      $(ROS_SETUP)"
	@echo "  Task:     $(BRIDGE_TASK)"
	@echo "  Envs:     $(BRIDGE_ENVS)"
	@echo "  Renderer: $(RENDERER)"
	@echo "  Go delay: $(GO_DELAY)s"
	@echo "  Run dir:  $(CURDIR)/$(RUN_DIR)"
	@echo ""
	source "$(ROS_SETUP)" && \
	if [ "$(SOURCE_FLIGHTSTACK_WS)" = "1" ] && [ -f "$(abspath $(FLIGHTSTACK_DIR))/install/setup.bash" ]; then \
		echo "  Also:     $$(realpath '$(abspath $(FLIGHTSTACK_DIR))/install/setup.bash')"; \
		source "$(abspath $(FLIGHTSTACK_DIR))/install/setup.bash"; \
	fi && \
	$(VENV_ACTIVATE) && \
	export PYTHONPATH="$(CURDIR):$$PYTHONPATH" && \
	export ISAAC_RUN_DIR="$(CURDIR)/$(RUN_DIR)" WANDB_DIR="$(CURDIR)/$(RUN_DIR)/wandb" && \
	python ros_bridge/interface_node.py \
		--run-dir "$(CURDIR)/$(RUN_DIR)" \
		--task $(BRIDGE_TASK) \
		--num_envs $(BRIDGE_ENVS) \
		--go_delay_sec $(GO_DELAY) \
		--renderer $(RENDERER) \
		--real-time \
		$(SIM_HEADLESS_FLAG) \
		$(ARGS)
endef

## Launch Isaac Sim with ROS bridge (for flightstack integration)
.PHONY: sim
sim: SIM_HEADLESS_FLAG :=
sim:
	$(call _sim_ros_bridge)

## Launch Isaac Sim headless with ROS bridge
.PHONY: sim-headless
sim-headless: SIM_HEADLESS_FLAG := --headless
sim-headless:
	$(call _sim_ros_bridge)

############################################################################################################
# Full stack — Isaac Sim + flightstack + rosbag
############################################################################################################

## Isaac + isaac_sim_bridge + autonomy stack (tmuxp session from main_flightstack)
.PHONY: stack-sim fly fly-no-record
stack-sim: _check-flightstack _check-tmuxp
	@echo "════════════════════════════════════════════════════════════"
	@echo "  Isaac Sim + flightstack (tmux: isaac_sim_stable_loop)"
	@echo "  Flightstack: $(abspath $(FLIGHTSTACK_DIR))"
	@if [ -f "$(ROS2_WS)/install/setup.bash" ]; then echo "  ROS2_WORKSPACE=$(abspath $(ROS2_WS)) (unified colcon)"; fi
	@echo "════════════════════════════════════════════════════════════"
	@if [ -f "$(ROS2_WS)/install/setup.bash" ]; then export ROS2_WORKSPACE="$(abspath $(ROS2_WS))"; fi; \
	cd $(abspath $(FLIGHTSTACK_DIR)) && bash tests/scripts/run_stable_loop.sh $(ARGS)

fly: stack-sim
fly-no-record: stack-sim

## Print two-terminal commands (no tmux)
.PHONY: stack-sim-print
stack-sim-print: _check-flightstack
	@if [ -f "$(ROS2_WS)/install/setup.bash" ]; then export ROS2_WORKSPACE="$(abspath $(ROS2_WS))"; fi; \
	cd $(abspath $(FLIGHTSTACK_DIR)) && bash tests/scripts/run_stable_loop.sh --no-tmux $(ARGS)

## Check flightstack is built
.PHONY: _check-flightstack
_check-flightstack:
	@if [ ! -d "$(FLIGHTSTACK_DIR)/install" ]; then \
		echo "ERROR: Flightstack not built. Run: cd $(FLIGHTSTACK_DIR) && make build-local"; \
		exit 1; \
	fi

.PHONY: _check-tmuxp
_check-tmuxp:
	@if ! command -v tmuxp &>/dev/null; then \
		echo "ERROR: tmuxp not found.  pip install tmuxp   or: make stack-sim-print"; \
		exit 1; \
	fi

############################################################################################################
# ROS 2 — main_flightstack (ros2.repos)
############################################################################################################

## Import $(ROS2_REPOS) into ROS2_WS/src (install vcstool: pip install vcstool)
.PHONY: ros2-import
ros2-import:
	@if [ ! -f "$(ROS2_REPOS)" ]; then \
		echo "ERROR: ROS2_REPOS not found: $(ROS2_REPOS)"; exit 1; \
	fi
	@mkdir -p $(ROS2_WS)/src
	@if ! command -v vcs &> /dev/null; then \
		echo "ERROR: vcstool not found. pip install vcstool"; exit 1; \
	fi
	cd $(ROS2_WS)/src && vcs import . < "$(ROS2_REPOS)"
	@echo "Imported into $(ROS2_WS)/src from $(ROS2_REPOS)"
	@echo "Next:  make ros2-symlink-bridge ROS2_WS=$(ROS2_WS)"
	@echo "       make ros2-import-stack-deps ROS2_WS=$(ROS2_WS)   # optional docs"
	@echo "       cd $(ROS2_WS) && rosdep install --from-paths src --ignore-src -r -y"
	@echo "       make ros2-build ROS2_WS=$(ROS2_WS)"

## Alias for ros2-import (vcs import main_flightstack from ros2.repos)
.PHONY: vcs
vcs: ros2-import

## Symlink this repository's ros_bridge into the colcon workspace (single copy, editable)
.PHONY: ros2-symlink-bridge
ros2-symlink-bridge:
	@mkdir -p $(ROS2_WS)/src
	ln -sfn "$(CURDIR)/ros_bridge" "$(ROS2_WS)/src/isaac_drone_racer_ros_bridge"
	@echo "Linked $(ROS2_WS)/src/isaac_drone_racer_ros_bridge -> $(CURDIR)/ros_bridge"

## Import main_flightstack minimal.repos (e.g. docs) — requires ros2-import first
.PHONY: ros2-import-stack-deps
ros2-import-stack-deps:
	@if [ ! -f "$(ROS2_WS)/src/main_flightstack/repos/minimal.repos" ]; then \
		echo "ERROR: $(ROS2_WS)/src/main_flightstack/repos/minimal.repos missing. Run: make ros2-import"; \
		exit 1; \
	fi
	cd "$(ROS2_WS)/src/main_flightstack" && vcs import . < repos/minimal.repos
	@echo "Imported main_flightstack/minimal.repos under $(ROS2_WS)/src/main_flightstack"

## colcon build (after ros2-import + rosdep)
.PHONY: ros2-build
ros2-build:
	@if [ ! -d "$(ROS2_WS)/src" ]; then \
		echo "ERROR: No src at $(ROS2_WS). Run: make ros2-import"; exit 1; \
	fi
	bash -lc "source $(ROS_SETUP) && cd $(ROS2_WS) && colcon build --symlink-install $(ARGS)"

############################################################################################################
# Docker — Isaac Sim + NVIDIA Container Toolkit
############################################################################################################

## Install Docker Engine + compose plugin + NVIDIA Container Toolkit (Ubuntu 22.04/24.04; requires sudo)
.PHONY: install-docker-nvidia
install-docker-nvidia:
	sudo apt-get update
	sudo apt-get install -y ca-certificates curl gnupg
	sudo install -m 0755 -d /etc/apt/keyrings
	sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
	sudo chmod a+r /etc/apt/keyrings/docker.asc
	sudo sh -c 'echo "deb [arch=$$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $$(. /etc/os-release && echo $$VERSION_CODENAME) stable" > /etc/apt/sources.list.d/docker.list'
	sudo apt-get update
	sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
	curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
	curl -sSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
		sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
		sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
	sudo apt-get update
	sudo apt-get install -y nvidia-container-toolkit
	sudo nvidia-ctk runtime configure --runtime=docker
	@echo "Done. Log out/in or run: sudo systemctl restart docker"

## Verify GPU is visible inside containers (requires toolkit + nvidia-smi on host)
.PHONY: docker-gpu-check
docker-gpu-check:
	docker run --rm --gpus all nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi

.PHONY: docker-lab-build
docker-lab-build:
	$(DOCKER_COMPOSE) build $(ARGS)

.PHONY: docker-lab-up
docker-lab-up:
	@mkdir -p $(RUN_DIR)/{logs,wandb,checkpoints,videos,evals,data}
	@NV="$${NVIDIA_VISIBLE_DEVICES:-$${CUDA_VISIBLE_DEVICES:-all}}"; \
	ISAAC_RUN_DIR=$(CURDIR)/$(RUN_DIR) NVIDIA_VISIBLE_DEVICES="$$NV" HEADLESS=$(HEADLESS) \
	FLIGHTSTACK_HOST_PATH=$(abspath $(FLIGHTSTACK_DIR)) \
	$(DOCKER_COMPOSE) up $(ARGS)

.PHONY: docker-lab-down
docker-lab-down:
	$(DOCKER_COMPOSE) down $(ARGS)

############################################################################################################
# Test & lint
############################################################################################################

## Run unit tests
.PHONY: test
test:
	$(VENV_ACTIVATE) && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/ -v $(ARGS)

## Run smoke test (zero-action env check)
.PHONY: test-smoke
test-smoke:
	$(VENV_ACTIVATE) && python tests/smoke_test.py --headless $(ARGS)

## Dry-run every phony Makefile target; check help text and export placeholder (no venv/Isaac)
.PHONY: smoke-makefile
smoke-makefile:
	@python3 tests/makefile_smoke.py $(ARGS)

## Run pre-commit linters
.PHONY: lint
lint:
	@if command -v pre-commit &> /dev/null; then \
		pre-commit run --all-files; \
	else \
		echo "pre-commit not found. Install: pip install pre-commit"; \
	fi

############################################################################################################
# Clean
############################################################################################################

## Remove training logs and outputs
.PHONY: clean
clean:
	rm -rf logs/ runs/ recordings/ wandb/ .neptune/ output/ outputs/ videos/
	@echo "Cleaned training outputs."

## Remove venv
.PHONY: clean-venv
clean-venv:
	rm -rf $(VENV_DIR)
	@echo "Removed $(VENV_DIR)."

## Remove everything: venv + logs + external deps
.PHONY: purge
purge: clean clean-venv
	rm -rf external/
	@echo "Purged all generated files."
