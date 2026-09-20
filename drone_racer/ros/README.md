# Isaac Drone Racer ROS Bridge

ROS 2 node that runs the Isaac Lab drone sim and streams telemetry to ROS while accepting RC override commands from the autonomy stack.

## Documentation (main_flightstack)

The **authoritative** sim topic contract, launch order, tmux workflows, and tuning notes live in **main_flightstack**:

- [`src/interfaces/sim/INTERFACING.md`](https://github.com/openalpharesearch/main_flightstack/blob/main/src/interfaces/sim/INTERFACING.md) — Isaac ↔ stack mapping, `/rc/motor_actions`, `/sim/go`, adapter (`isaac_sim_bridge`), thrust mapping, troubleshooting.
- **Top-level README** — `ros2 launch autonomy_launch isaac_bridge.launch.py` then `sim.launch.py`, optional `ros2 run planning plan_offline`, links to shared **[airobotics-ucberkeley/docs](https://github.com/airobotics-ucberkeley/docs)** (**v2** branch) and `docs/TUNING.md` when docs are imported (`DEPENDENCIES_FILE=general.repos make import-deps`).

This file summarizes **this repository’s** `interface_node` entrypoint; keep it aligned with INTERFACING when the stack changes.

### Layout of this package

- **`drone_racer/ros/scripts/`** — Mixed helpers:
  - **`play_*.py`** — Full **Isaac Lab + skrl** policy evaluation with **ROS 2** publishers/subscribers (same stack as `drone_racer/training/skrl/play.py`, plus telemetry topics). These are not “just ROS setup”; they load checkpoints and run the skrl `Runner` inside the sim.
  - **`verify_telemetry.py`** — **ROS 2 only** (no Isaac, no skrl): subscribes to bridge topics to confirm messages arrive. Use after sourcing ROS; no Isaac venv required beyond what `rclpy` needs.
- **`drone_racer/ros/launch/`** — `*.launch.py` plus helpers (`play_flightstack.py`, `play_ros.py`) that also drive Isaac for **main_flightstack**-style integration; prefer **`scripts/`** for new skrl+ROS **policy play** variants so `launch/` stays oriented toward launch files and flightstack glue.

## Build (ROS 2 workspace)

1. Build the message package first, then the bridge:

   ```bash
   cd /path/to/your/ros_ws
   # Copy or symlink packages into src (e.g. idr_autonomy_msgs, isaac_ros_bridge)
   colcon build --packages-select idr_autonomy_msgs isaac_ros_bridge
   source install/setup.bash
   ```

2. If you use `main_flightstack` and its `autonomy_msgs` instead of the local `idr_autonomy_msgs`, build that workspace and source it; the node will fall back to `autonomy_msgs.msg.DroneState` if `idr_autonomy_msgs` is not available.

## Run the bridge (sim + telemetry)

From the **isaac_drone_racer_private** repository root, with Isaac Lab environment active (conda/venv) and ROS 2 sourced:

```bash
cd /path/to/isaac_drone_racer_private
source /opt/ros/humble/setup.bash
source /path/to/ros_ws/install/setup.bash   # if you built idr_autonomy_msgs / isaac_ros_bridge

PYTHONPATH=$PWD:$PYTHONPATH python3 drone_racer/ros/interface_node.py \
  --task Isaac-Drone-Racer-A2RL-full-Play-v5 \
  --num_envs 1 \
  --headless
```

Or, if the bridge is installed in your workspace:

```bash
ros2 run isaac_ros_bridge isaac_ros_bridge_node --ros-args -p task:=Isaac-Drone-Racer-A2RL-full-Play-v5
```

(Note: `ros2 run` requires the Isaac Lab Python env and `PYTHONPATH` to include this repository root so `tasks` and `utils` import correctly.)

## Verify telemetry

With the bridge running in another terminal:

```bash
source /opt/ros/humble/setup.bash
python3 /path/to/isaac_drone_racer_private/ros_bridge/scripts/verify_telemetry.py
```

You should see `OK` for `/drone/state/pose`, `/drone/state/twist`, `/drone/state/raw`, and `/drone/state/rc_active`. Optional topics show `OK` if the bridge publishes them.

## Capture RL policy outputs for controller tuning

To see what the RL policy outputs that interface successfully with Isaac Sim (for tuning the main_flightstack PD controller and matching transforms):

1. **Run the RL policy with logging** (from repo root, with Isaac Lab env active):

   ```bash
   python drone_racer/training/skrl/play.py --task Isaac-Drone-Racer-A2RL-full-Play-v5 --num_envs 1 --use_pretrained_checkpoint --log 1
   ```

   Add `--headless` if you have no display; add `--real-time` for real-time stepping. After one episode, a CSV is written under `logs/skrl/drone_racer/.../log_<timestamp>.csv` with columns: **px, py, pz**, **qw, qx, qy, qz**, **vx, vy, vz**, **wx, wy, wz**, **a1, a2, a3, a4** (motor actions in [-1,1]), **w1..w4**, **time**.

2. **Compare with main_flightstack**: Use `main_flightstack/tests/scripts/record_stack_outputs_for_tuning.py` while running the stack with the bridge; compare the two CSVs (action ranges and state evolution). See `main_flightstack/src/interfaces/sim/INTERFACING.md` (Tuning the controller using the RL policy).

Quick topic check:

```bash
ros2 topic list
ros2 topic echo /drone/state/pose --once
ros2 topic echo /drone/state/raw --once
```

## Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/drone/state/pose` | geometry_msgs/Pose | Drone pose (position + orientation) |
| `/drone/state/twist` | geometry_msgs/Twist | Linear and angular velocity |
| `/drone/state/raw` | std_msgs/Float32MultiArray | Raw 16-D observation vector |
| `/drone/state/rc_active` | std_msgs/Bool | True when RC override is active |
| `/drone/state/obs_full` | std_msgs/Float32MultiArray | Full observation (if longer than 16) |
| `/drone/scene/target_pose` | geometry_msgs/PoseStamped | Current gate/target pose |
| `/camera/image_raw` | sensor_msgs/Image | Camera image (if enabled) |
| `/localization_msg` | autonomy_msgs/DroneState or idr_autonomy_msgs/DroneState | Fused state for flight stack |
| `/sim/go` | std_msgs/Bool | Published once after `--go_delay_sec` (default 2 s); signals autonomy may start |

**Subscribed:**

| Topic | Type | Description |
|-------|------|-------------|
| `/rc/override` | mavros_msgs/OverrideRCIn | RC commands from multiplexer (PWM channels) |
| `rc/cmd_pwm` | mavros_msgs/OverrideRCIn | Same as above when main_flightstack sim.launch remaps mux output here |
| `/rc/motor_actions` | std_msgs/Float32MultiArray | 4-D motor actions in [−1,1], order **FL, FR, RR, RL** (same as main_flightstack PD / INTERFACING.md); preferred when recent |
| `/rc/override_legacy` | std_msgs/Float32MultiArray | [roll, pitch, thrust, yaw] normalized (optional) |

When no RC command is received (or after `--rc_timeout` seconds), the drone is commanded to hover (zero action). Use `--go_delay_sec` to control when `/sim/go` is published so the main_flightstack can start autonomy after hover is established.

## Try the bridge with main_flightstack

**With Isaac Sim (full sim):**

1. Terminal 1 — start the Isaac bridge (from this repo with Isaac Lab env and ROS 2 sourced):
   ```bash
   cd /path/to/isaac_drone_racer_private
   source /opt/ros/humble/setup.bash
   source /path/to/main_flightstack/install/setup.bash
   PYTHONPATH=$PWD:$PYTHONPATH python3 drone_racer/ros/interface_node.py \
     --task Isaac-Drone-Racer-A2RL-full-Play-v5 --num_envs 1 --real-time --go_delay_sec 2
   ```
2. Terminal 2 — start main_flightstack adapter + stack:
   ```bash
   cd /path/to/main_flightstack
   source install/setup.bash
   ros2 launch autonomy_launch isaac_bridge.launch.py
   ros2 launch autonomy_launch sim.launch.py
   ```
   Pre-compute the reference trajectory once (from **main_flightstack** repo): `ros2 run planning plan_offline`. After **GO** (automatic from `--go_delay_sec` or press Enter when `go_override_enter` prompts), trajectory replay and the cascaded PD controller run; the PD publishes **`/rc/motor_actions`** directly (see INTERFACING.md). The bridge steps the sim only after it sees motor actions (or falls back to PWM on `rc/cmd_pwm` via thrust mapping when that path is active).

   **Reproducible workflow:** From main_flightstack, `./tests/scripts/run_stable_loop.sh` (or `tmuxp load tests/tmux/isaac_keep_alive.yml` + `isaac_stack_rerun.yml`) — see INTERFACING.md § Launch.

**Without Isaac (adapter + stack only):** From the **main_flightstack** repo root, run the dummy publisher, then the adapter + stack:

   ```bash
   python3 tests/scripts/run_sim_bridge_with_dummy_isaac.py --go-delay 5
   # other terminal
   ros2 launch autonomy_launch isaac_bridge.launch.py
   ros2 launch autonomy_launch sim.launch.py
   ```

   Details: `main_flightstack/src/interfaces/sim/INTERFACING.md` (“Try the bridge without Isaac”).
