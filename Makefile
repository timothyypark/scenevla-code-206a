# Runtime overrides: make test PYTHON=/path/to/isaac/python ARGS='-q'
SHELL := /bin/bash
PYTHON ?= vendor/env_isaaclab5/bin/python
RUN := uv run --no-project --python $(PYTHON) python
ARGS ?=
.DEFAULT_GOAL := help

.PHONY: help setup train play sim pilot view ros test test-isaac smoke-makefile
help:
	@echo 'make setup           Install the pinned Isaac Sim 5.1 / Python 3.11 runtime'
	@echo 'make train ARGS=...  Train through actual Betaflight (actor, firmware and plant paths required)'
	@echo 'make play ARGS=...   Evaluate an actor through Betaflight'
	@echo 'make sim ARGS=...    Launch an Isaac policy rollout'
	@echo 'make pilot ARGS=...  Run the Costa Mesa diagnostic pilot (exact/live/visdr)'
	@echo 'make view ARGS=...   Inspect a track in Isaac'
	@echo 'make ros ARGS=...    Start the ROS observation bridge'
	@echo 'make test           Run PyTest with CUDA_VISIBLE_DEVICES=0'
	@echo 'make test-isaac      Run PyTest inside a launched Isaac runtime'
	@echo 'make smoke-makefile Check command expansion without launching jobs'

setup:
	./setup.sh

train:
	$(RUN) -m drone_racer.training.train_betaflight_policy $(ARGS)

play:
	$(RUN) -m drone_racer.interfaces.evaluate_sitl_policy $(ARGS)

sim:
	$(RUN) -m drone_racer.training.rsl_rl.play $(ARGS)

pilot:
	PY=$(PYTHON) scripts/run_pilot_costa_mesa.sh $(ARGS)

view:
	$(RUN) -m drone_racer.viz.view_track $(ARGS)

ros:
	$(RUN) -m drone_racer.ros.interface_node $(ARGS)

test:
	CUDA_VISIBLE_DEVICES=0 $(RUN) -m pytest tests $(ARGS)

test-isaac:
	CUDA_VISIBLE_DEVICES=0 $(RUN) scripts/validation/isaac_pytest.py tests/isaac $(ARGS)

smoke-makefile:
	$(RUN) tests/makefile_smoke.py
