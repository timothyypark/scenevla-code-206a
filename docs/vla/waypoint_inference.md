# Fly a waypoint policy in Isaac

The default episode starts in the nighttime practice scene, facing the lower opening of the first stacked PVC gate. A recorded demonstration exercises the entire simulation without credentials or model weights. Select Codex, GPT, or a scene-finetuned OpenVLA-Mini checkpoint to replace the demonstration with image-conditioned inference.

## Run a first flight

Use the existing Isaac Sim 5.1 and Isaac Lab 2.3.1 environment. The launcher finds the local interpreter or accepts `ISAAC_PYTHON`. The ROS controller uses the host ROS 2 Humble installation and its Python 3.10 message bindings. It needs `rclpy`, `mavros_msgs`, standard ROS message packages, NumPy, YAML, SciPy and colcon. Run from the repository root with a fresh output directory for each episode.

```bash
git lfs pull
scripts/setup_vla.sh
scripts/setup_vla_inference.sh --ros
scripts/run_vla_inference.sh isaac --mode hover --output outputs/waypoint_runs/first-flight
```

Git LFS supplies the prepared nighttime assets. The setup scripts prepare the pinned AIGP flightstack and firmware source, then build a private clocked Betaflight binary and ROS messages under `outputs/waypoint_tools/`. Isaac renders the onboard camera headlessly. The default Isaac hover run starts the upstream ROS geometric controller and simulates a three-second inference delay per recorded reply. For a faster check with the same controller mathematics and actual Betaflight, use the numerical rigid body.

```bash
scripts/run_vla_inference.sh numeric --mode pause --delay 0.15 --output outputs/waypoint_runs/paused
```

## From image to motors

1. Isaac captures 640×360 RGB from the body-mounted camera. The worker receives a 224×224 frame, the mission instruction, and the simulated mocap pose at exposure. The model backends also receive the static authored map from the training release. The numerical test plant supplies only the recorded backend.
2. Each model returns three rows for 0.5, 1.0 and 1.5 seconds after exposure. All rows use the same capture position and heading. Columns are forward, left, up in metres, and yaw change in radians. A persistent worker runs outside the flight loop. Each episode has at most one outstanding request.
3. The executor transforms the rows to the world frame, splices the path onto the current position and velocity reference, and gives the last waypoint zero terminal velocity. It checks speed, acceleration, yaw rate and swept clearance against the course geometry before accepting a plan. An expired or obstructed plan leaves the current reference in force.
4. At 50 Hz, the ROS bridge publishes the interpolated reference on `/desired_pose`. The AIGP geometric controller consumes `/state/vehicle` and emits RC on `/rc/override`. The bridge drives a private Betaflight 4.4.3 SITL instance and advances the firmware clock at 8 kHz. Motor outputs drive a 400 Hz rigid body in PhysX. The numerical and Isaac plants use Alex’s rectangular Archer B2 inertia, 6/11 ms loaded motor lag and 0.54/0.41 roll/pitch authority. The reduced motor model uses an affine PWM-to-thrust approximation.
5. The default flight has zero wind. Its synthetic position measurement has a slowly varying bias of up to 12 mm on each horizontal axis and 4.2 mm vertically. Periods range from 14 to 20 seconds. The velocity measurement includes the bias derivative. The flight controller corrects what it senses, so the actual rigid body moves gently around a fixed waypoint. The camera and the model's exposure pose both follow the simulated body. Set `--hover-drift 0` for ideal nominal feedback. External ROS localization supplies its own drift.
6. In hover and pause modes, the controller reaches the three predicted positions at 1, 2 and 3 simulated seconds by default. The longer time allows gentler acceleration and braking. Continuous mode uses the original exposure deadlines. For the original benchmark settings use `--waypoint-time-scale 1 --hover-drift 0 --wind 0.075`. Wind, when enabled, is a continuous sinusoidal acceleration on each axis with seed-selected phases. It has no gust events.

## Inference timing and state feedback

| Mode | While inference runs | On reply |
| --- | --- | --- |
| `hover` (default) | The controller, firmware and plant keep stepping. The next exposure waits for the previous segment to finish and the vehicle to settle. | Start the new horizon after the reply. Reject it if the capture pose has drifted more than 15 cm or 15 degrees. |
| `pause` | The simulator withholds the next tick from the entire embedded loop. Only the worker’s wall clock advances. | Resume from the capture instant. The embedded controller uses the upstream geometric implementation. |
| `continuous` | Continue the previously accepted segment and query up to three times per simulated second. | Drop elapsed horizons and join the remaining path. Hold at the prior endpoint if all horizons expired. |

The stock ROS supervisor uses wall-time watchdogs. Select `--controller ros` for live hover or continuous runs and `--controller embedded` for coordinated pause. By default, live Isaac selects ROS, while numerical runs and pause select embedded. A provider error or `--timeout` (default 30 wall seconds) lets the active plan finish, then holds for one simulated second and ends the episode with a failure.

Default controller feedback is simulated mocap. `--feedback state_noise` uses the repository’s seeded degraded-state scenario. All models receive exposure-aligned simulated mocap to match the OpenVLA training observations. For an independently launched ROS estimator, use `--controller ros --feedback external`, publish a valid time-aligned `autonomy_msgs/VehicleState` on `/state/vehicle` in the course map frame, and consume simulation `/clock`. The bridge publishes `/imu/data_raw`, `/arducam/image_raw` and `/arducam/camera_info` for Isaac. This configuration waits for estimator readiness up to `--startup-timeout` wall seconds. The verified flights below use simulated mocap. The separate flightstack localization launch requires camera calibration and map-frame alignment for this scene.

Use a distinct `--port-offset`, `--ros-domain` and output directory for concurrent episodes. The defaults are 4600 and localhost-only ROS domain 87.

## Supply a model

The model adapters use the scene release at `outputs/datasets/controller_scene_waypoints_1000_v1`. Set `--release` to override it. The launcher checks the scene, layout, composite and hardware hashes against the release. Model episodes use `--duration` simulated seconds (default 90). To try a different task, supply `--instruction` and optionally `--start X Y Z YAW` in world metres and radians.

**Codex with ChatGPT sign-in.** Install the Codex CLI on the simulator host. Check `codex login status` for “Logged in using ChatGPT”. If needed, run `codex login` and choose ChatGPT sign-in. The simulator launches one ephemeral `codex exec` session per exposure. Each sends the camera frame, instruction, map and pose, and uses your Codex allowance. The CLI selects its default model unless you pass `--model`. Its version and selected model appear in `requests/worker.log`. The invocation uses a temporary working directory, read-only sandbox and JSON output schema. Shell tools, plugins, apps and web search are disabled. The existing executor validates each reply. See the [Codex non-interactive guide](https://developers.openai.com/codex/noninteractive/).

Start with one held-out exposure, then run a short paused gate flight. `--timeout` is wall seconds per reply. `--duration` is simulated flight time. Give each invocation a fresh output directory.

The Codex worker accepts `--codex-prompt baseline` (default), `settle` for explicit stopping and clause transitions, or `calibrated` to add the toy landmark viewing distances and elevation measured on the controller training split. These three styles use the same input fields. The experimental `gate-history` style adds up to 12 earlier observed XYZ positions to the calibrated prompt for a standalone passage. Use it in a chronological flight to supply that history. The chosen style is recorded in the flight or offline report. [Matched experiment and reproduction commands](evidence/codex_prompt_study/README.md)

```bash
scripts/run_vla_inference.sh offline --backend codex --count 1 --timeout 90 \
    --output outputs/waypoint_runs/codex-frame-01
scripts/run_vla_inference.sh isaac --backend codex --mode pause --duration 9 --timeout 90 \
    --output outputs/waypoint_runs/codex-gate-01
```

In a nine-second paused Isaac flight, signed-in Codex (`gpt-6.2-sol`) supplied five accepted plans. The vehicle crossed the lower opening at 3.80 simulated seconds, cleared it at 5.86 seconds and disarmed. Replies took 9.1–10.0 wall seconds each. Position tracking RMS was 4.1 cm. This was one flight with seed 31 and nominal simulated mocap.

**GPT.** Fill in `OPENAI_API_KEY` and `OPENAI_MODEL` in the shell environment. Choose an API model supporting image input and strict structured output on the Responses API. The request includes the camera frame, instruction, pose and map. The repository includes blank placeholders in `.env.example`. To use a private `.env` copy, export its values before launch.

```bash
set -a
source .env
set +a
scripts/run_vla_inference.sh isaac --backend gpt --mode hover --output outputs/waypoint_runs/gpt-01
```

**OpenVLA-Mini.** The December 5 archive and its Ben-3ep successor run locally with the included worker setup. For the newer checkpoint, restore step 2,208 and its matching decoder statistics, then pass its path with `--checkpoint`. [Checkpoint restoration](../../checkpoints/ben-3ep/README.md) · [Ben-3ep flight evidence](evidence/ben_checkpoint_comparison/README.md)

From the project root, use an existing Python 3.10 CUDA environment with PyTorch 2.5.1, torchvision 0.20.1, NumPy, SciPy, Pillow and the base Transformers dependencies. The setup uses a pinned copy of the scene trainer in `../openvla-mini` (override with `OPENVLA_SOURCE`). It fetches only the public Qwen tokenizer and configuration. Subsequent local flights use the cached files offline.

```bash
uv run --no-project --python 3.11 python scripts/import_openvla_checkpoint.py ~/Downloads/vla_12_5.zip
OPENVLA_BASE_PYTHON="$HOME/miniconda3/envs/env_isaaclab/bin/python" scripts/setup_openvla_inference.sh
scripts/run_vla_inference.sh offline --backend openvla --seed 43 --one-per-task --output outputs/waypoint_runs/local-heldout
```

The importer streams the supplied checkpoint into `outputs/models/vla_12_5` and maps the training machine's base-model path to the fork's registered Qwen architecture. The isolated fork restores the full vision, language and projector state from this checkpoint. Both model and runtime stay under ignored output directories. For a different trained run, set `OPENVLA_PYTHON` to the interpreter with the scene-conditioned trainer fork and its model dependencies installed. Set `OPENVLA_CHECKPOINT` to the trained `RUN/checkpoints/*.pt`; the loader reads `RUN/config.json` and `RUN/dataset_statistics.json`. It expects the 12-dimensional `drone_scene_waypoint` normalization statistics. The worker loads the checkpoint once and uses the fork’s metric waypoint decoder. Select the worker GPU with `--model-device`. Allow GPU memory for both Isaac rendering and the resident model. See the [scene-conditioned OpenVLA training handoff](scene_waypoint_training.md).

```bash
scripts/run_vla_inference.sh isaac --backend openvla --mode pause --model-device cuda:0 --output outputs/waypoint_runs/openvla-01
```

## Evaluate results

`report.json` contains termination reason, accepted request count, position RMS, maximum hover error, collisions, gate passages and disarm state. For the default instruction, the scorer checks the executed path for a directed crossing and exit through the specified opening. `execution_passed` covers the flight loop and `task_success` records the geometric outcome. A custom instruction has `task_success: null` until a corresponding scorer is supplied. `trace.json` records achieved and commanded poses, controller state estimate, RC, motors and hold intervals. `decisions.json` records per-request capture/application times, wall latency and rejection reasons. The `requests/` directory contains the exact input pixels, pose and reply.

To compare models independently of flight control, sample identical exposures from the held-out split using the same seed and count. The evaluator requires the original source campaign under `outputs/synthetic/` (override with `--campaign`). It verifies recorded state and returns position and yaw errors for each horizon in `offline.json`. The hold baseline predicts zero displacement and yaw change.

```bash
scripts/run_vla_inference.sh offline --backend hold --seed 31 --count 4 --output outputs/waypoint_runs/offline-hold
# Repeat with --backend codex, --backend gpt or --backend openvla and a fresh output path.
```

Use `--one-per-task` in place of `--count` to draw one held-out flight from every task family, then one eligible camera exposure from each selected flight. Set `--frames-per-flight 4` to sample once from each quarter of the eligible image ticks. Use `--count 100` to cover every flight in this release’s test split. Matching selection flags and seed give both backends the same flight IDs and ticks. The report includes the mission, reference, prediction, returned count and attempted count. Mean errors use the returned predictions. A provider error is retained with the affected sample.

The following individual recorded-policy flights crossed and exited the lower opening, avoided collision and disarmed. All used seed 31 and nominal simulated mocap. RMS measures executed position against the controller reference. It measures the control loop independently of model accuracy.

| Plant and controller | Inference mode | Injected wall delay | Accepted plans | RMS tracking error | Max hover error |
| --- | --- | ---: | ---: | ---: | ---: |
| Isaac PhysX and ROS | Hover | 3 s | 10 | 1.94 cm | 5.24 cm |
| Numerical and ROS | Continuous | 0.02 s | 45 | 0.97 cm | 3.20 cm |
| Numerical and embedded | Pause | 0.15 s | 10 | 1.83 cm | 4.84 cm |

The integration suite exercises the public flight launcher, real firmware across a wall-clock pause, rejection of an obstructed path, worker timeout and late replies, and the GPT image/JSON contract against a mocked transport. Run it after the setup steps above.

```bash
RUN_VLA_SITL=1 scripts/run_vla_cpu.sh -m pytest -q \
    tests/vla/test_clocked_waypoints.py tests/vla/test_waypoint_execution.py tests/vla/test_waypoint_policies.py
```
