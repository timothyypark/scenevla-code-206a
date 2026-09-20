# Simulation

`flightstack_sim` in this repository owns the numerical and Isaac Sim/PhysX runtimes. The sibling flightstack `src/sim` only owns ROS transport and launch integration. Both flight
backends run **Betaflight 4.4.3**: the geometric controller sends RC sticks over
MSP, Betaflight runs its rate PID and mixer, and its four motor outputs drive the
selected rigid body. The plant returns gyro and specific force to firmware.
Isaac adds gate collisions, a rendered forward camera, and an overview camera.
There is no ideal rate servo downstream of Betaflight.

The vehicle spawns at the configured start position with body +x aimed at the
first gate centre. The shared heading helper also supplies the transformer
evaluation's initial yaw; the stacked gate no longer determines spawn heading.

The numerical plant is self-contained and CPU-only, following the same boundary
as Cakeflight's motor simulation. This package does not move or restart
Cakeflight's training jobs. ROS and Isaac are optional; numerical imports need
neither. `flightstack_sim.approximate` retains the inexpensive, explicitly approximate rate
model for controller regression tests.

```mermaid
flowchart LR
  reference[Track reference] --> controller[Geometric controller]
  state[State feedback] --> controller
  controller --> rc[RC mapper]
  rc --> firmware[Betaflight SITL PID and mixer]
  firmware --> motors[Four motor commands]
  motors --> plant[Numeric or Isaac rigid body]
  plant --> imu[Gyro and specific force]
  imu --> firmware
  plant --> state
```

## Launch-pad orientation

Both plants start at the pad centre with zero velocity. The tail points toward
the double gate, with the first gate ahead for the clockwise course. On the
surveyed map this is position `[0, 0, 1.35]`; the yaw comes from the selected
map's `start.yaw`, in radians. The start yaw is authored in the survey YAML and propagated by
`tools/scripts/build_gate_map.py`; restarting either simulator uses it.

Transformer evaluation uses its own frozen map and the same geometric rule,
not the surveyed map's numeric yaw. Its evaluation reset removes training
position jitter and updates the initial sensor/history samples before inference.
Frozen checkpoint/map/training-reset files are preserved. The clockwise route
and mandatory gate entrance directions are unchanged.

## Standalone local flights

Run from the flightstack root. Build the existing firmware package once with
`make sitl-build`; the binary defaults to
`external/betaflight/obj/main/betaflight_SITL.elf`. Each flight starts its own
firmware process with a copy of the packaged simulation EEPROM and disarms and
terminates it on exit. It refuses to take over occupied SITL ports.

```bash
make sim SCRIPT_ARGS='--task hover --duration 10'
make sim SCRIPT_ARGS='--duration 180'
make sim SCRIPT_ARGS='--scenario state_noise --duration 180'

# Use an installed Isaac Sim 6 / Isaac Lab 3 interpreter.
make sim-isaac ISAAC_PYTHON=/path/to/isaac/python \
  SCRIPT_ARGS='--viz kit --task hover --duration 10 --hold'
```

The common options include `--firmware /path/to/betaflight_SITL.elf`,
`--attach` (attach to an already running, disarmed local SITL), `--root`,
`--output`, `--controller geometric|ros`, `--task track|hover`, and `--dt`.
No serial hardware path is accepted. Stock transport uses loopback TCP
5761/5762 and UDP 9002/9003. Do not run `bf_sitl bench` alongside a flight.

Reports are `flight.json`, `flight.npz`, and an interactive `flight.html` under
`runs/sim/numeric` or `runs/sim/isaac`. A full track pass requires all 23 ordered
crossings, no scored collision, and clean disarming. A hover pass requires the
requested duration and a maximum position error below 1 m. A short track run
is **incomplete**, even when its actuator/physics pipeline works. Failures keep
their logs and traces and return a nonzero exit status.

Isaac also writes `camera.png`, `overview.png`, and timestamped `camera.npz`.
Its 640×360 pinhole camera uses the supplied primary camera mount with centered,
square pixels, zero lens distortion and zero camera/IMU time offset. The
matching `kalibr_imucam_chain.yaml` is written beside the images; never give
synthetic rectified images the hardware distortion or measured capture delay.
The overview depicts the actual PhysX body, not playback of a numeric trajectory.

## ROS launch

The complete sensor stack is launched from the sibling flightstack:

```bash
make isaac ISAAC_PYTHON=/path/to/isaac/python \
  LAUNCH_ARGS='config:=config/sim/archer_b2_costa_mesa.yaml'
```

This starts visible Isaac and RViz, Betaflight SITL, OpenVINS, GateNet segmentation,
HSV frame checks, PnP, ESKF and geometric control. `task:=hover` selects a hover
check. `autostart:=false` leaves the simulated vehicle waiting for an explicit
arm request. See the flightstack's `src/launch/README.md` for calibration,
initialization and split host/container instructions.

The world YAML selects `gate_map`, optional `gate_asset` and `light_intensity`;
paths are absolute or relative to the flightstack root. Standalone plants accept
the same file with `--world-config`. Rendering, scoring, control and gate fixes
therefore use the same course. These options select the supported gate-course
scene; they do not load arbitrary USD environments.

For plant-only controller bring-up:

Build and source the normal ROS workspace, including `sim`, `bf_sitl`, `control`,
`betaflight_control`, and the current `autonomy_msgs` (including BodyRateCommand).
`uv` must be on PATH. Launch sets localhost-only ROS domain 87 for every child.

```bash
ros2 launch sim sim.launch.py root:="$PWD" backend:=numeric
ros2 launch sim sim.launch.py root:="$PWD" backend:=isaac \
  isaac_python:=/path/to/isaac/python
# Equivalent root Make target:
make sim-ros ARGS='backend:=numeric'
```

The launch starts the **ROS geometric controller**, bridge, selected plant and
live RViz. By default it arms the simulated FC and starts software tracking
automatically, in this order: required streams and neutral commands are healthy
for 0.5 s, software arm is accepted, simulated AUX1 arms Betaflight, then the
vehicle idles on its supported landing pad for **10 real seconds** before
tracking starts and the support releases. Any readiness/stream loss aborts
and disarms this simulation; it never resumes a failed takeoff automatically.
`armed_idle_seconds:=10` sets the ROS sequence; standalone flights use
`--armed-idle-seconds 10`. Flight reports record the observed armed dwell.
The Isaac pad is elevated to the surveyed starting altitude; this is a
supported launch fixture, not a validated ground takeoff/landing controller.

`autostart:=false` waits for `/sim_bridge/arm` (std_srvs/Trigger).
`/sim_bridge/disarm` lowers simulated AUX1. Required-process failure shuts the
launch down; RC loss separately lowers throttle and AUX1 after 200 ms.

`feedback:=truth` explicitly selects synthetic controller bring-up: the bridge publishes
synthetic `VehicleState` on `/state/vehicle`. This does **not** test VIO or ESKF.
`feedback:=external` removes that publisher entirely, leaving localization in
sole ownership of `/state/vehicle`. Start an estimator explicitly with the
exported simulation calibration before enabling that mode. The launch does not
silently replace a missing or uninitialized estimator with ground truth.

| Interface | Meaning |
| --- | --- |
| `/rc/override` | ROS controller RC input to the bridge |
| `/state` | Actual simulated firmware armed/connected state |
| `/battery` | Explicit constant 24 V simulation battery |
| `/clock` | Plant simulation timeline, including the supported startup fixture |
| `/sim/odometry`, `/sim/vehicle` | Ground truth and live RViz body |
| `/sim/motors` | Betaflight wire commands in M1–M4 order |
| `/imu/data_raw` | FLU body gyro and nongravitational specific force |
| `/arducam/image_raw`, `/arducam/camera_info` | Isaac rendered RGB and matching intrinsics |

Isaac runs in its own interpreter. A loopback UDP link (9010/9011) carries
state/RC between it and the ROS process; atomic camera files carry images with
their original simulation timestamps. This avoids mixing Isaac and ROS Python
ABIs. IMU/state delivery is sampled by the bridge; it is not a sensor-noise or
latency model. The ROS bridge never connects to the physical aircraft driver.

For a ROS container with Isaac on the host, share this checkout, use host
networking, and split the launch:

```bash
# ROS environment; /ws is the shared checkout.
ros2 launch sim sim.launch.py root:=/ws plant:=false backend:=isaac \
  output:=/ws/runs/sim/isaac
# Host, same output directory and firmware built for the host's libc.
make sim-isaac ISAAC_PYTHON=/path/to/isaac/python \
  SCRIPT_ARGS='--viz kit --controller ros --hold'
```

`plant:=false` leaves the external plant under its caller's lifecycle. Stop both
commands when finished. A host-built firmware binary may not run inside an
older container libc; build it for that container or run the plant on the host.

## Fast regression and saved replay

```bash
make sim-approximate SCRIPT_ARGS='--scenario suite --seeds 1 2 3'
make sim-replay TRACE=runs/sim/numeric/flight.npz
make sim-rviz
uv run --group test pytest src/sim/test
uv run --group test ruff check src/sim
```

Replay publishes only `/sim/{markers,truth,estimate,reference}`; use
`src/sim/rviz/gates.rviz` for saved traces and `live.rviz` for the active bridge.

## Model and validation limits

Both motor plants use Archer mass, restored rectangular inertia and drag from
`calibrations/aigp_drone691460/dynamics/archer_b2_hw.yaml`. Affine PWM-to-thrust,
6/11 ms motor lag, and 0.54/0.41 roll/pitch torque factors remain priors. PWM
fraction is `(PWM - mincommand) / 1000`; the shipped firmware has mincommand
1000 and armed minimum throttle 1070, corresponding to wire values 0 and 0.07.

This implementation uses the flightstack's **asynchronous** SITL protocol.
`timing_validated` is false: it does not import Cakeflight's separate instrumented
8 kHz lockstep firmware branch or claim hardware timing equivalence. Reports
retain intermittent firmware failsafes and incomplete courses. Camera publication
also does not establish a complete GateNet → OpenVINS → ESKF closed-loop flight.
See [validation](../../docs/SIM_BRIDGE_VALIDATION.md) for the measured scope.
