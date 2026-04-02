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
#   make sim            # launch Isaac Sim with ROS bridge for flightstack
#
# Prerequisites:
#   - Ubuntu 22.04, Python 3.10, NVIDIA GPU (CUDA 12+)
#   - uv (curl -LsSf https://astral.sh/uv/install.sh | sh)
#
############################################################################################################

SHELL := /bin/bash
.ONESHELL:
.SHELLFLAGS := -c

VENV_DIR     := env_isaaclab
VENV_PYTHON  := $(VENV_DIR)/bin/python
VENV_PIP     := $(VENV_DIR)/bin/pip
VENV_ACTIVATE := source $(VENV_DIR)/bin/activate

# Isaac Sim / IsaacLab versions
ISAACSIM_VERSION := 4.5.0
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
ROS_SETUP       := /opt/ros/humble/setup.bash

# Timestamped run dir: output/<datetime>/{logs,wandb,checkpoints,videos,evals,data}
RUN_DIR         ?= output/$(shell date +%Y-%m-%d_%H-%M-%S)
ROS2_WS         ?= $(abspath ../ros2_ws)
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
	@echo "  make sim                Launch Isaac Sim with ROS bridge"
	@echo "  make sim-headless       Launch headless (no GUI)"
	@echo ""
	@echo "Full stack (requires main_flightstack built):"
	@echo "  make fly                Isaac Sim + ROS bridge + flightstack + rosbag"
	@echo "  make fly-no-record      Isaac Sim + ROS bridge + flightstack (no bag)"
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
	@echo "ROS 2 workspace (main_flightstack via ros2.repos):"
	@echo "  make ros2-import        vcs import ros2.repos into ROS2_WS (default ../ros2_ws/src)"
	@echo "  make ros2-build         colcon build in ROS2_WS (source ROS first)"
	@echo ""
	@echo "Docker (NVIDIA Isaac Sim base + bind-mount repo):"
	@echo "  make install-docker-nvidia  Host: Docker Engine + NVIDIA Container Toolkit (sudo, Ubuntu)"
	@echo "  make docker-gpu-check   nvidia-smi in a CUDA image (verifies --gpus all works)"
	@echo "  make docker-lab-build   docker compose build (ROS2=1 for ROS in image)"
	@echo "  make docker-lab-up      compose up (+ GPU via toolkit; mount flightstack)"
	@echo "  make docker-lab-down    compose down"
	@echo ""
	@echo "Override defaults:  make train TASK=Isaac-Drone-Racer-v0 NUM_ENVS=512"
	@echo "Run dir:             make sim RUN_DIR=output/manual_run"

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

## Launch Isaac Sim with ROS bridge (for flightstack integration)
.PHONY: sim
sim:
	@mkdir -p $(RUN_DIR)/{logs,wandb,checkpoints,videos,evals,data}
	@echo "Launching Isaac Sim with ROS bridge..."
	@echo "  Task:     $(BRIDGE_TASK)"
	@echo "  Envs:     $(BRIDGE_ENVS)"
	@echo "  Renderer: $(RENDERER)"
	@echo "  Go delay: $(GO_DELAY)s"
	@echo "  Run dir:  $(CURDIR)/$(RUN_DIR)"
	@echo ""
	$(VENV_ACTIVATE) && \
	export ISAAC_RUN_DIR="$(CURDIR)/$(RUN_DIR)" WANDB_DIR="$(CURDIR)/$(RUN_DIR)/wandb" && \
	python ros_bridge/interface_node.py \
		--run-dir "$(CURDIR)/$(RUN_DIR)" \
		--task $(BRIDGE_TASK) \
		--num_envs $(BRIDGE_ENVS) \
		--go_delay_sec $(GO_DELAY) \
		--renderer $(RENDERER) \
		--real-time \
		$(ARGS)

## Launch Isaac Sim headless with ROS bridge
.PHONY: sim-headless
sim-headless:
	@mkdir -p $(RUN_DIR)/{logs,wandb,checkpoints,videos,evals,data}
	$(VENV_ACTIVATE) && \
	export ISAAC_RUN_DIR="$(CURDIR)/$(RUN_DIR)" WANDB_DIR="$(CURDIR)/$(RUN_DIR)/wandb" && \
	python ros_bridge/interface_node.py \
		--run-dir "$(CURDIR)/$(RUN_DIR)" \
		--task $(BRIDGE_TASK) \
		--num_envs $(BRIDGE_ENVS) \
		--go_delay_sec $(GO_DELAY) \
		--headless \
		--real-time \
		$(ARGS)

############################################################################################################
# Full stack — Isaac Sim + flightstack + rosbag
############################################################################################################

## Launch full stack: Isaac Sim + ROS bridge + flightstack + rosbag recording
.PHONY: fly
fly: _check-flightstack
	@echo "════════════════════════════════════════════════════════════"
	@echo "  Full Stack Launch: Isaac Sim + Flightstack + Rosbag"
	@echo "════════════════════════════════════════════════════════════"
	cd $(FLIGHTSTACK_DIR) && \
	source $(ROS_SETUP) && source install/setup.bash && \
	bash scripts/launch_and_record.sh $(ARGS)

## Launch full stack without rosbag recording
.PHONY: fly-no-record
fly-no-record: _check-flightstack
	cd $(FLIGHTSTACK_DIR) && \
	source $(ROS_SETUP) && source install/setup.bash && \
	bash scripts/launch_and_record.sh --no-record $(ARGS)

## Check flightstack is built
.PHONY: _check-flightstack
_check-flightstack:
	@if [ ! -d "$(FLIGHTSTACK_DIR)/install" ]; then \
		echo "ERROR: Flightstack not built. Run: cd $(FLIGHTSTACK_DIR) && make build-local"; \
		exit 1; \
	fi

############################################################################################################
# ROS 2 — main_flightstack (ros2.repos)
############################################################################################################

## Import ros2.repos into ROS2_WS/src (install vcstool: pip install vcstool)
.PHONY: ros2-import
ros2-import:
	@mkdir -p $(ROS2_WS)/src
	@if ! command -v vcs &> /dev/null; then \
		echo "ERROR: vcstool not found. pip install vcstool"; exit 1; \
	fi
	cd $(ROS2_WS)/src && vcs import . < $(CURDIR)/ros2.repos
	@echo "Imported into $(ROS2_WS)/src. Add this repo's ros_bridge as a package, e.g.:"
	@echo "  ln -sf $(CURDIR)/ros_bridge $(ROS2_WS)/src/isaac_drone_racer_ros_bridge"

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
	ISAAC_RUN_DIR=$(CURDIR)/$(RUN_DIR) HEADLESS=$(HEADLESS) \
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
