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
#   - Ubuntu 22.04, NVIDIA GPU (CUDA 12+); Python 3.11 is provisioned by uv
#   - uv (curl -LsSf https://astral.sh/uv/install.sh | sh)
#   Toolchain versions live in setup.sh (single source of truth).
#
############################################################################################################

SHELL := /bin/bash
.ONESHELL:
.SHELLFLAGS := -c

# Vendored toolchain: IsaacLab checkout + venv live under vendor/ (gitignored,
# rebuilt by setup.sh; relocate an old flat layout with `make vendor-migrate`).
VENDOR_DIR   := vendor
ISAACLAB_DIR := $(VENDOR_DIR)/IsaacLab
VENV_DIR     := $(VENDOR_DIR)/env_isaaclab5
VENV_PYTHON  := $(VENV_DIR)/bin/python
VENV_PIP     := $(VENV_DIR)/bin/pip
VENV_ACTIVATE := source $(VENV_DIR)/bin/activate

# Training defaults (106B-ported Q1 line; A2RL line: Isaac-Drone-Racer-A2RL-13gate-v8)
TASK         ?= Isaac-Drone-Racer-Q1-106B-v7
PLAY_TASK    ?= Isaac-Drone-Racer-Q1-106B-Play-v7
NUM_ENVS     ?= 4096
PLAY_ENVS    ?= 1
CHECKPOINT   ?=
RENDERER     ?= RayTracedLighting
VISER_BUS    ?= /dev/shm/aigp_q2.bus
VISER_PORT   ?= 7007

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
	@echo "Setup (toolchain lives in $(VENDOR_DIR)/; train/play/test auto-run it when missing):"
	@echo "  make setup              Full setup via setup.sh (Isaac Sim 5.1 + IsaacLab $(ISAACLAB_DIR) + venv $(VENV_DIR))"
	@echo "  make vendor-migrate     Relocate an old flat IsaacLab/ + env_isaaclab5/ into $(VENDOR_DIR)/ (no reinstall)"
	@echo "  make check              Verify installation"
	@echo ""
	@echo "Training:"
	@echo "  make train              Train PPO with skrl (TASK=$(TASK), NUM_ENVS=$(NUM_ENVS))"
	@echo "  make play               Evaluate skrl policy (PLAY_TASK=$(PLAY_TASK))"
	@echo "  make train-rsl          Train recurrent (GRU) PPO with RSL-RL"
	@echo "  make play-rsl           Evaluate RSL-RL policy"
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
	@echo "  make ros2-symlink-bridge  ln -s this repo's drone_racer/ros into ROS2_WS/src"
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
	@echo "Override defaults:  make train TASK=Isaac-Drone-Racer-Q2-16gate-v8 NUM_ENVS=512"
	@echo "Run dir:             make sim RUN_DIR=output/manual_run"
	@echo "Sim + ROS only:      make sim-headless SOURCE_FLIGHTSTACK_WS=0   # skip main_flightstack install"

############################################################################################################
# Setup
############################################################################################################

## Full setup — one source of truth: setup.sh (Isaac Sim 5.1 pip + IsaacLab
## v2.3.1 editable + torch cu128 + skrl 1.4.3 + this project). Idempotent:
## skips if the venv already imports isaaclab; FORCE=1 rebuilds from scratch.
.PHONY: setup
setup:
	@if [ "$(FORCE)" != "1" ] && [ -x "$(VENV_PYTHON)" ] && \
		"$(VENV_PYTHON)" -c "import isaaclab, drone_racer" 2>/dev/null; then \
		echo "Toolchain OK at $(VENV_DIR) (FORCE=1 to rebuild)."; \
	else \
		./setup.sh; \
	fi
	@echo ""
	@echo "════════════════════════════════════════════════════════════"
	@echo "  Setup complete. Activate with:  source $(VENV_DIR)/bin/activate"
	@echo "════════════════════════════════════════════════════════════"

# Autosetup guard: any target that needs the venv order-depends on this.
# Missing venv -> full setup.sh run; present venv -> zero cost.
$(VENV_PYTHON):
	./setup.sh
.PHONY: ensure-env
ensure-env: | $(VENV_PYTHON)

## Relocate a pre-vendor flat layout (./IsaacLab, ./env_isaaclab5) into
## vendor/ without reinstalling: moves both dirs, then rewrites the absolute
## paths baked into the venv (script shebangs, editable .pth/egg-link,
## direct_url.json, RECORD) from the old locations to the new ones.
.PHONY: vendor-migrate
vendor-migrate:
	@set -e; \
	mkdir -p $(VENDOR_DIR); \
	[ -d IsaacLab ] && mv IsaacLab $(ISAACLAB_DIR) && echo "moved IsaacLab -> $(ISAACLAB_DIR)" || true; \
	[ -d env_isaaclab5 ] && mv env_isaaclab5 $(VENV_DIR) && echo "moved env_isaaclab5 -> $(VENV_DIR)" || true; \
	old_lab="$(CURDIR)/IsaacLab"; new_lab="$(CURDIR)/$(ISAACLAB_DIR)"; \
	old_venv="$(CURDIR)/env_isaaclab5"; new_venv="$(CURDIR)/$(VENV_DIR)"; \
	grep -rlZ --binary-files=without-match -e "$$old_lab" -e "$$old_venv" \
		"$(VENV_DIR)/bin" "$(VENV_DIR)"/lib/python*/site-packages 2>/dev/null \
		| xargs -0 -r sed -i "s|$$old_lab|$$new_lab|g; s|$$old_venv|$$new_venv|g"; \
	"$(VENV_PYTHON)" -c "import isaaclab, skrl, torch, drone_racer" \
		&& echo "vendor-migrate OK: venv imports isaaclab + skrl + project from $(VENDOR_DIR)/" \
		|| { echo "vendor-migrate: import check FAILED — run ./setup.sh"; exit 1; }
	@$(MAKE) --no-print-directory test ARGS="-q"

## Optional W&B + Hugging Face Hub + python-dotenv
.PHONY: setup-tracking
setup-tracking: ensure-env
	$(VENV_ACTIVATE) && uv pip install -e ".[tracking]"
	@echo "Tracking extras installed."

## Verify installation works
.PHONY: check
check: ensure-env
	@echo "Checking installation..."
	@$(VENV_ACTIVATE) && python -c "import isaaclab; print(f'  isaaclab: {isaaclab.__file__}')" && \
	$(VENV_ACTIVATE) && python -c "import torch; print(f'  torch: {torch.__version__} cuda={torch.cuda.is_available()}')" && \
	$(VENV_ACTIVATE) && python -c "import skrl; print(f'  skrl: {skrl.__version__}')" && \
	$(VENV_ACTIVATE) && python -c "import drone_racer; print('  project: OK')" && \
	echo "All checks passed."

############################################################################################################
# Training
############################################################################################################

## Train PPO policy (headless by default)
.PHONY: train
train: ensure-env
	@mkdir -p $(RUN_DIR)/{logs,wandb,checkpoints,videos,evals,data}
	$(VENV_ACTIVATE) && \
	export ISAAC_RUN_DIR="$(CURDIR)/$(RUN_DIR)" WANDB_DIR="$(CURDIR)/$(RUN_DIR)/wandb" && \
	python drone_racer/rl/skrl/train.py \
		--task $(TASK) \
		--headless \
		--num_envs $(NUM_ENVS) \
		$(if $(CHECKPOINT),--checkpoint $(CHECKPOINT),) \
		$(ARGS)

## Evaluate / play trained policy (GUI)
.PHONY: play
play: ensure-env
	@mkdir -p $(RUN_DIR)/{logs,wandb,checkpoints,videos,evals,data}
	$(VENV_ACTIVATE) && \
	export ISAAC_RUN_DIR="$(CURDIR)/$(RUN_DIR)" WANDB_DIR="$(CURDIR)/$(RUN_DIR)/wandb" && \
	python drone_racer/rl/skrl/play.py \
		--task $(PLAY_TASK) \
		--num_envs $(PLAY_ENVS) \
		$(if $(CHECKPOINT),--checkpoint $(CHECKPOINT),) \
		$(ARGS)

## Train recurrent (GRU) PPO policy with RSL-RL (headless by default)
.PHONY: train-rsl
train-rsl: ensure-env
	@mkdir -p $(RUN_DIR)/{logs,wandb,checkpoints,videos,evals,data}
	$(VENV_ACTIVATE) && \
	export ISAAC_RUN_DIR="$(CURDIR)/$(RUN_DIR)" WANDB_DIR="$(CURDIR)/$(RUN_DIR)/wandb" && \
	python drone_racer/rl/rsl_rl/train.py \
		--task $(TASK) \
		--headless \
		--num_envs $(NUM_ENVS) \
		$(if $(CHECKPOINT),--checkpoint $(CHECKPOINT),) \
		$(ARGS)

## Evaluate / play RSL-RL trained policy (GUI)
.PHONY: play-rsl
play-rsl: ensure-env
	@mkdir -p $(RUN_DIR)/{logs,wandb,checkpoints,videos,evals,data}
	$(VENV_ACTIVATE) && \
	export ISAAC_RUN_DIR="$(CURDIR)/$(RUN_DIR)" WANDB_DIR="$(CURDIR)/$(RUN_DIR)/wandb" && \
	python drone_racer/rl/rsl_rl/play.py \
		--task $(PLAY_TASK) \
		--num_envs $(PLAY_ENVS) \
		$(if $(CHECKPOINT),--checkpoint $(CHECKPOINT),) \
		$(ARGS)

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
	python drone_racer/ros/interface_node.py \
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
sim: ensure-env
	$(call _sim_ros_bridge)

## Launch Isaac Sim headless with ROS bridge
.PHONY: sim-headless
sim-headless: SIM_HEADLESS_FLAG := --headless
sim-headless: ensure-env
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

## Symlink this repository's drone_racer/ros into the colcon workspace (single copy, editable)
.PHONY: ros2-symlink-bridge
ros2-symlink-bridge:
	@mkdir -p $(ROS2_WS)/src
	ln -sfn "$(CURDIR)/drone_racer/ros" "$(ROS2_WS)/src/isaac_drone_racer_ros_bridge"
	@echo "Linked $(ROS2_WS)/src/isaac_drone_racer_ros_bridge -> $(CURDIR)/drone_racer/ros"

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
# Track viewer — look at every gate, from a browser
############################################################################################################

VIEW_TASK   ?= Isaac-Drone-Racer-Q2-16gate-Play-v8
VIEW_MODE   ?= orbit
MJPEG_PORT  ?= 8082
DOCKER_COMPOSE_VIZ := docker compose -f docker/docker-compose.viz.yaml

## Render the track offscreen, serve it at http://localhost:$(MJPEG_PORT)/ (VIEW_MODE=orbit|tour)
# DISPLAY is unset deliberately: with a software X server in the environment
# Kit takes the GLX path and dies with GLXBadFBConfig before reaching RTX.
.PHONY: view-track
view-track: ensure-env
	env -u DISPLAY OMNI_KIT_ACCEPT_EULA=YES $(VENV_PYTHON) -u scripts/view_track.py \
		--task $(VIEW_TASK) --mode $(VIEW_MODE) --mjpeg $(MJPEG_PORT) $(ARGS)

## Same scene through Kit's interactive WebRTC viewport (http://localhost:8211)
.PHONY: view-track-webrtc
view-track-webrtc: ensure-env
	env -u DISPLAY OMNI_KIT_ACCEPT_EULA=YES $(VENV_PYTHON) -u scripts/view_track.py \
		--task $(VIEW_TASK) --mode $(VIEW_MODE) --livestream 2 $(ARGS)

.PHONY: docker-viz-build
docker-viz-build:
	$(DOCKER_COMPOSE_VIZ) build $(ARGS)

## Containerised viewer: MJPEG on $(MJPEG_PORT), noVNC desktop on 6080
.PHONY: docker-viz-up
docker-viz-up:
	VIEW_ARGS="--mode $(VIEW_MODE)" MJPEG_PORT=$(MJPEG_PORT) \
	$(DOCKER_COMPOSE_VIZ) up $(ARGS)

.PHONY: docker-viz-down
docker-viz-down:
	$(DOCKER_COMPOSE_VIZ) down $(ARGS)

############################################################################################################
# Test & lint
############################################################################################################

## Run unit tests
.PHONY: test
test: ensure-env
	$(VENV_ACTIVATE) && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/ -v $(ARGS)

## Run smoke test (zero-action env check)
.PHONY: test-smoke
test-smoke: ensure-env
	$(VENV_ACTIVATE) && python tests/smoke_test.py --headless $(ARGS)

## Dry-run every phony Makefile target; check help text (no venv/Isaac)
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

## Train the Q2 end-to-end deploy-matched policy, publishing poses for the viewer
.PHONY: train-e2e-viz
train-e2e-viz: ensure-env
	$(VENV_ACTIVATE) && \
	AIGP_VISER_BUS=$(VISER_BUS) OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=.:scripts \
	python drone_racer/rl/rsl_rl/train.py \
		--task Isaac-Drone-Racer-Q2-E2E-Deploy-v10 --headless --num_envs $(NUM_ENVS) $(ARGS)

## Browser view of a running headless job (physics in Isaac, drawing client-side)
.PHONY: view-live
view-live:
	vendor/env_viser/bin/python -m drone_racer.viz.app --bus $(VISER_BUS) --port $(VISER_PORT) $(ARGS)
