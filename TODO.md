# TODO — Isaac Drone Racer

Consolidated backlog from repo audit, README “Next Steps”, and inline `TODO` comments. Prioritize based on your roadmap.

## Critical / correctness

- [ ] **Gate USD asset**: Vendor or document how to obtain `assets/gate/gate.usd` (referenced by `track_generator.py`). Current tree may not include it; runtime failure if missing.
- [x] **Setup vs README**: Aligned README badge and text to Isaac Sim **4.5.0** to match `setup.sh`.
- [ ] **IsaacLab install path**: Document or automate explicit IsaacLab (`isaaclab_tasks`, `isaaclab_rl`) installation if `isaacsim` alone is insufficient after `setup.sh`.

## Recent work (2026-03)

- [x] DreamerV3 wrapper and training script
- [x] Policy export pipeline (JAX to PyTorch)
- [ ] Camera-based DreamerV3 training (use `Isaac-Drone-Racer-A2RL-cam-v3` task)

---

## Dead code / cleanup

- [ ] **`assets/cf2x.py`**: `CRAZYFLIE_CFG` is never imported; either wire an env variant that uses Crazyflie or remove / move to an examples folder to avoid confusion.
- [ ] **`ros_bridge/sitl.py`**: Standalone SITL bridge; ensure README cross-link or package as an optional `console_scripts` entry if it should be first-class.

## Documentation & DX

- [x] **`scripts/skrl/train.py` docstring**: Examples updated from `DroneRacer-v0` to `Isaac-Drone-Racer-v0`.
- [x] **`scripts/skrl/play.py` docstring**: Same ID cleanup as train.
- [ ] **pre-commit workflow**: Runs on branch `master`; confirm default branch name (`main` vs `master`) so CI actually runs.

## Config / maintainability

- [ ] **Dedupe A2RL configs**: `env_cfgs/a2rl_*.py` share large duplicated blocks; extract a shared base `SceneCfg` / `MDP` mixin to reduce drift.
- [ ] **Camera resolution**: `env_cfgs/base_track.py` — make tiled camera width/height configurable (noted TODO: 1000×1000 hardcoded).
- [ ] **Track generator**: Replace hardcoded gate USD path with config / `retrieve_file_path` or Isaac asset resolver (noted TODO in `track_generator.py`).
- [ ] **Centralize constants**: `SKRL_VERSION` in train/play (and any duplicates) → small `isaac_drone_racer.constants` or shared module.
- [ ] **Timezone**: Train script hardcodes `US/Pacific` for log dirs (TODO in `train.py`).

## Features (from README Next Steps)

- [ ] Data-driven aerodynamic model pipeline (sys-id, calibration, sim forces).
- [ ] Detailed power / battery discharge model.
- [ ] Policies from onboard sensors only (camera + IMU), reducing privileged state reliance.

## Testing & quality

- [ ] Expand automated tests beyond `tests/test_dynamics.py` (e.g. mocked MDP terms, track generator structure).
- [ ] Optional: GPU CI smoke job (heavy; may stay manual).

## Nice-to-have

- [ ] **Hydra**: Expose `num_envs` default for `scripts/tools/smoke_test.py` via env or config (TODO in `smoke_test.py`).
- [ ] **Reset interval**: `scripts/tools/smoke_test.py` hardcodes reset every 300 steps (TODO).
- [ ] **`extension.toml`**: Fill `apt_deps` / `ros_ws` if packaging as a full Omniverse extension with system deps.

---

When closing an item, remove it here or move to a closed section in your changelog / release notes.
