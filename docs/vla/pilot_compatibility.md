# Transmitter compatibility and manual-flight qualification

This workflow adds independently implemented compatibility with Benjamin Finch's
[Open Drone Racing Sim](https://github.com/benjfinc/open-drone-practice-sim/tree/270ddd4d636ed6405b1add01f5f041015d7f89d0).
It uses the reference calibration schema, normalization, switch thresholds and
Mode 2 prompts. No reference PID, mixer, dynamics or renderer source is included.
The USB radio is an input device only. All RC output goes to loopback Betaflight
4.4.3 SITL. Alex's measured Archer B2 plant and the prepared splat geometry are
unchanged. Scene alignment remains an image estimate (~0.21 m RMS), not a survey.
See the [verification report](pilot_compatibility_validation.md) for the tested
revision, hardware, measurements and remaining acceptance work.

## Launch

Use the existing Isaac 5.1 / Isaac Lab 2.3.1 / Python 3.11 installation and complete
the [asset/setup workflow](teleop.md) first. No Isaac environment migration is needed.

```bash
# Terminal A: fixed calibrated Arducam, native status HUD, one controller owner.
scripts/run_vla.sh --control-source hid

# Or one adjustable, synthetic pilot camera (recorded as such, not Arducam calibration).
scripts/run_vla.sh --control-source hid --pilot-camera --hfov 90 --uptilt 20

# Terminal B: connect the radio in USB Joystick/HID mode.
scripts/run_vla_hid.sh --calibration /path/to/config/calibration.yaml --show-status

# Optional reference rate matching: use the pilot's effective config_used.yaml.
scripts/run_vla_hid.sh --calibration /path/to/config/calibration.yaml \
  --rates-config /path/to/run/config_used.yaml --rate-profile pro --show-status

# Read raw controls without opening the simulator command socket.
scripts/run_vla_hid.sh --calibration /path/to/config/calibration.yaml --dry-run --show-raw
```

The HID launcher uses its own locked `tools/hid` environment with pygame-ce and
PyYAML. It does not import Isaac, ROS, ModernGL or Numba. SDL events are pumped in
the background while the Isaac window has focus. Original calibration files are
never modified. Raw input is recorded under `outputs/vla_hid/`; private calibration
contents and the SDL identity are saved in local evidence, not committed to Git.

## Calibration and verification

If no existing calibration exists, use the same style of guided workflow as the
reference: rest positions, throttle/yaw/pitch/roll sweeps, positive directions,
ARM, rate preset and optional RESET switches. Axis and button switches are
supported; preset axes can have two or three positions.

```bash
scripts/run_vla_hid.sh --calibrate --device Zorro \
  --calibration /path/to/new/calibration.yaml
```

`--device` must uniquely match the SDL device name. An absent or ambiguous device
does not fall back to joystick zero. The wizard refuses to overwrite a file.
The generated YAML retains the reference field names and can be imported there.

Before each connection can arm, enter **v + Enter** in the HID terminal. Follow
the positive/negative endpoint and switch prompts, then confirm centered sticks,
throttle low, and ARM/RESET off. Even an existing `verified: true` file requires
this live check. A disconnected or replaced device returns to unverified state.
No armed commands are transmitted during verification. After reconnecting,
validate again and cycle ARM off/on; the simulator never resets automatically.

## Controls

| Control | Behavior |
| --- | --- |
| Mode 2 sticks | Left throttle/yaw, right pitch/roll; no pre-applied rates/expo |
| ARM switch | Arm below 5% throttle; off disarms |
| RESET switch | Explicit reset with ARM off, after disarm/collision |
| Preset switch | Decoded and logged; firmware profile is locked for the session |
| HID terminal `a` + Enter | Arm toggle only when no ARM switch was calibrated |
| HID terminal `d`, `r`, `q` + Enter | Disarm, reset while ARM off, quit/disarm |
| Isaac Space / R | Disarm / reset while ARM off |
| Isaac F / [ / ] | Toggle 90°/115° FOV / adjust tilt by 5° on pilot camera only |
| Isaac C | FPV / native external inspection view |
| Isaac H or Tab / F12 | Toggle HUD / save a local screenshot |

The native Isaac application supplies normal window management. A custom chase
camera and duplicate full-screen/menu implementation are not provided. FPV is the
acceptance view; external inspection is optional. The HUD exposes source, armed
state, input state, throttle, firmware profile, render cadence, real-time factor,
FOV/tilt and warnings. The HUD is excluded from recorded RGB.

`scripts/run_vla.sh --keyboard` remains available with its original controls.
Use the simulator's default `--control-source auto` or explicit `keyboard` for it.
Two publishers cannot own the session at once. Ownership is tied to source UUID
and UDP endpoint; a safe release or timeout permits a new disarmed owner.

## Firmware profiles and input safety

The simulator reads the active profile and slot, rates type/parameters, deadbands,
throttle mid/expo/limit, RX map/mincheck, smoothing fields and ARM modes via MSP.
With no reference config, it retains the packaged Archer settings. Opt-in rate
changes are RAM-only in the private SITL process; no EEPROM save or physical FC
configuration is performed. Startup or the first verified HID publisher can
provide the reference profile. After configuration/arming, changes require a
simulator restart. A different preset switch position produces a visible warning.

`configs/vla/open_drone_rates.yaml` is an interoperability example, **not** the
pilot's effective configuration. It contains default/pro/max/Betaflight examples.
`--rate-profile` overrides the effective file's default selection. Config overlays
must already be resolved, as they are in reference `config_used.yaml`.

Actual rates use firmware's 10 deg/s units, while expo and throttle settings have
1% resolution. `profile_comparison.json` records verified readback and static
reference-versus-configured target comparisons. Those calculated targets are
explicitly distinguished from measured firmware setpoints. Throttle `mincheck`,
the firmware lookup table, smoothing and the different airframe remain relevant
to feel; identical trajectories are not promised. Original PID gains remain intact.

The AETR frame is `[roll,pitch,throttle,yaw,ARM,1000,1000,1000]`. The receiver checks
integer PWM ranges, source ownership, monotonic sequence/sample time and a 200 ms
expiry. It already drains to the newest valid command; cumulative stop/reset
counters preserve actions across coalescing and dropped packets. A high-throttle
arm request is rejected without stopping Isaac. The independent firmware RC and
motor watchdogs remain enabled. Legacy external `sim.transport.Datagram` messages
are accepted in auto/external mode, with receive-time expiry because they lack
sender timestamps. Use the new publisher for sample-age guarantees.

## Rendering, recording and timing

The default uses **CPU PhysX plus GPU RTX/NuRec rendering** for one rigid body.
`--device cuda:0` enables the original GPU-physics path for comparison. Fixed
2.5 ms physics steps use absolute deadlines; rendering no longer adds a mandatory
sleep to every delayed physics cycle. This remains asynchronous wall-clock
Betaflight, not lockstep. Physics/Fabric are warmed and the fixture restored before
RC readiness. The default live view target is 25 Hz; `--display-hz` adjusts it.
The existing scene's 15 Hz recording budget is independent of the live cadence.
RGB readback occurs only for recording/screenshots. PNG encoding stays asynchronous.
Python cyclic garbage collection runs at disarmed boundaries: the Kit object graph
otherwise produced a measured 272 ms pause that blocked RC threads. Reference
counting remains active during flight, and the previous GC setting is restored at
exit. Long uninterrupted sessions still require memory qualification; the benchmark
records process-tree RSS and session peak RSS. Zero-duration physics sleeps are
avoided when recovering a missed deadline.

Only the selected camera has a sensor render product. The pilot camera preserves
the original Arducam USD optics, housing and mount. Changes to pilot optics are
recorded with each frame's actual intrinsics and body/optical transform. The
unchanged Arducam remains the default recorded stream. Image timestamps are never
stretched to hide slowdown.

Session output adds `profile_comparison.json`, `timing_trace.npz` and
`timing_summary.json`. Episode manifests include input calibration/device identity
and effective firmware settings. Input packets retain raw axes/buttons, normalized
sticks, sequence and timestamps; telemetry adds applied sequence, input age and
motor age. The standalone HID log retains every publication, including samples
coalesced by the receiver. Frames also record encoding/write time and input sequence.

```bash
# The existing inspection command also checks per-frame adjustable camera poses.
UV_CACHE_DIR=/tmp/uv-cache uv run --no-project \
  --python ../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python \
  python -m drone_vla.inspect outputs/vla/SESSION/episode_000000

# Automated repeated fixed-stick flights: performance evidence, not pilot signoff.
CUDA_VISIBLE_DEVICES=0 UV_CACHE_DIR=/tmp/uv-cache uv run --no-project \
  --python ../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python \
  python -m drone_vla.benchmark --output outputs/vla_validation/my_benchmark \
  --powered-seconds 65
```

The timing summary reports p50/p95/p99/max physics, render, camera, input/motor age
and schedule lag. It reports individual powered intervals to prevent short reset
cycles from being mistaken for uninterrupted flight. Idle timeout periods are
excluded from powered input/motor age statistics. Display latency remains null
until measured externally; GPU capture timing is not input-to-photon latency.
The benchmark ends after the requested accumulated **simulation** time in powered
flight; the timing trace independently measures powered wall time. Total session
RC gap includes disarmed garbage collection and episode closing, so inspect the
powered input-age trace alongside it. The timing gate requires an uninterrupted
60-second interval, at least 20 FPS, real-time factor at least 0.90, and no
powered input/motor age reaching 200 ms. The original target remains 1.0; the
0.90 working minimum reflects the pilot's explicit allowance for modest slowdown
and a somewhat faster target device. Clock lag is reported separately from input
age: allowing slower physics does not permit queued or stale controls.

## Verification and acceptance

Check `nvidia-smi` and use an available GPU; do not interrupt other workloads.
Linux device/socket access is required. Sandbox failures to access those devices
are environment failures, not passing tests.

```bash
# Actual SDL virtual hotplug + calibration/UDP; no physical radio claim.
UV_CACHE_DIR=/tmp/uv-cache uv run --project tools/hid --group dev \
  python -m pytest tests/vla/test_hid_sdl.py tests/vla/test_pilot_input.py -q

# Real firmware configuration/routing/watchdog; run separately from GPU sessions.
RUN_VLA_SITL=1 UV_CACHE_DIR=/tmp/uv-cache uv run --no-project \
  --python ../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python \
  python -m pytest tests/vla/test_pilot_firmware.py -q

# Real physics, splat rendering, all three signs, camera poses and recording.
CUDA_VISIBLE_DEVICES=0 RUN_VLA_GPU=1 UV_CACHE_DIR=/tmp/uv-cache uv run --no-project \
  --python ../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python \
  python -m pytest tests/vla/test_collection.py tests/vla/test_pilot_gpu.py -q
```

Replace the example interpreter with the existing `ISAAC_PYTHON` path on another
machine. Preserve the pinned sibling dependency and physical hardware data.

Release requires the actual transmitter/calibration, a 3–5 minute human session,
an uninterrupted recorded flight, stable sustained real-time control, measured
input-to-display p95 below the agreed target (initially 150 ms), and explicit pilot
signoff. Record external display measurements using a high-speed camera showing
the physical stick/switch and its visible screen response, retaining the original
video, frame rate and frame-pair annotations. Repeated automated flights are useful
regression evidence but cannot establish physical USB behavior, subjective handling,
display latency or human acceptance. Until those gates pass, the verdict remains
**NO-GO for expert trajectory collection**.
