# Nighttime net data collection

USB transmitter support, reference-compatible calibration, configurable pilot FPV,
firmware rate readback and the lightweight runtime are described in the
[pilot compatibility runbook](pilot_compatibility.md). The historical measurements
at the end of this document describe the original baseline, not current qualification.

This workflow requires Isaac Sim **5.1.0 / Isaac Lab 2.3.1**. Set `ISAAC_PYTHON`
to an existing compatible interpreter. By default the scripts try this checkout's
`vendor/env_isaaclab5/bin/python`, then the existing workstation installation at
`../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python`. Setup does not
install another Isaac runtime. For a new installation, the repository's `setup.sh`
provides the pinned runtime recipe; that script recreates its target environment,
so use it in a fresh checkout or deliberately select a fresh environment.
The shared `flightstack_sim` PhysX adapter now uses this runtime's WXYZ pose and
Torch APIs. Numeric plant telemetry remains ENU / FLU / WXYZ.

Run from this repository:

```bash
# Fetch the versioned binary assets after cloning.
git lfs install
git lfs pull

# Needed on a new checkout; requires access to the private flightstack repo.
# Optionally: export ISAAC_PYTHON=/path/to/isaac51/environment/bin/python
scripts/setup_vla.sh

# Opens the actual onboard Arducam view; starts disarmed.
scripts/run_vla.sh

# In another terminal, use the existing RC publisher, or this local keyboard adapter.
scripts/run_vla.sh --keyboard
```

The keyboard adapter uses the same `sim.transport.Datagram` RC interface as the
existing simulator. Enter arms at minimum throttle; I/K adjust held throttle by
10 us; W/S pitch, A/D roll, J/L yaw send short rate-stick pulses. Space disarms,
R explicitly resets, Esc exits and disarms. Keep this terminal focused when
piloting. Keyboard pulses are a basic input option; existing external RC sources
continue to work. The older ROS keyboard position-target controller is a different
control mode and must not run concurrently with manual rate input.

External commands are JSON UDP packets on loopback port 9011:

```json
{"rc": [1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000]}
```

Channel order is roll, pitch, throttle, yaw, AUX1 arm. Publish continuously at
50–100 Hz. AUX1 >=1600 requests arm; <1600 disarms. Remaining AUX channels stay
low, preserving the simulation EEPROM's rate mode. State is returned on port
9010. `{"rc": [1500,1500,1000,1500,1000], "reset": true}` resets while disarmed.
Use one publisher. The VLA receiver now enforces one endpoint/source owner and
accepts legacy external packets in auto/external mode. The new HID and keyboard
publishers also send sample timestamps, sequences and persistent stop/reset events.
`SIM_STATE_PORT` and `SIM_COMMAND_PORT` select isolated test ports.

The body starts held at the center, 0.45 m above the floor. Raising throttle after
arming releases this virtual fixture. This is an explicit supported starting-pose
assumption, not a validated physical floor takeoff. All subsequent flight motion
comes from actual Betaflight motor outputs through the existing motor model and
PhysX. Contact with either rigid decoration, floor, ceiling, or net terminates
the episode and disarms. The rotated full drone clearance envelope is checked
against the net on every physics step. Reset is explicit; holding the arm switch
after a crash does not restart flight. RC timeout and firmware watchdogs remain
active. The scene stays loaded between attempts.

## Scene geometry and provenance

`configs/vla/nighttime_net.json` selects the source exports and their separate
collision meshes. On this Isaac 5.1 installation, composing three separate NuRec
volumes left the inserted visuals absent. `scripts/prepare_vla.sh` therefore
bakes the existing Gaussian centers, scales, orientations, and spherical-harmonic
coefficients into one derived NuRec volume at
`assets/splats/nighttime_net/runtime/nighttime_net.usdz`. The complete runtime
and cleaned rebuild inputs are versioned with Git LFS in the
[asset bundle](../../assets/splats/nighttime_net/README.md). Checksums are verified
by `scripts/setup_vla.sh`, which uses the prepared scene without rebuilding it.
The active dog/dinosaur come from the 50k-capped reconstruction runs, retaining
45,398/47,603 Gaussians after cleanup; the rebuilt scene contains 1,093,001 total.
The optional rebuild uses pinned public 3DGRUT source and the locked CPU export
environment in `tools/splat_export/`, without retraining or modifying the source
exports. Re-run it after changing scene configuration; launch rejects a stale
configuration hash. Original metadata may contain historical paths, but no sibling
reconstruction checkout is needed to load or rebuild the scene. The
measured rectangular interior is **5.629 m along world X, 4.953 m along Y, and
3.376 m high**. World origin is the estimated center of its floor. Invisible
colliders enclose that volume; no legacy infinite racing floor is spawned.

Alignment uses COLMAP floor observations in frames 260/297/334 and the underside
of the white cross-beam in frame 630, anchored to the user's 3.376 m height.
Image-selected net edges position the measured rectangle. Source pixel selections,
floor residual, scale, and transforms are recorded in
`configs/vla/alignment_measurements.json`. Pixel coordinates use 540×960 views
of the original 2160×3840 frames. The resulting scale is about 1.91224 m per
training-coordinate unit. This is **image-estimated alignment**, with approximately
0.21 m RMS net-edge residual and a largest sampled discrepancy around 0.55 m.
The bundled/sagging net is not an exact rectangle. No independent survey-quality
alignment or <=2% held-out scale claim is made. Inspect the collision overlay
before treating these images as metrically accurate demonstration data.

Dog maximum span is 1.524 m (5 ft), dino maximum span 1.0668 m (3.5 ft), measured
as the greatest end-to-end distance between the cleaned Gaussian centers in 3D.
This includes diagonal and vertical extent; it is independent of the asset's yaw.
Gaussian tails have no finite hard surface. The preparation manifest records the
measured endpoints, scale, and axis extents. Both visuals and collision proxies
use that same transform. Earlier horizontal-box scaling produced maximum spans
of approximately 1.85 m and 1.32 m, respectively, and has been corrected.
Their bounding-box centers
are +1.35 m and -1.35 m along X, equal distances from the center with clearance
from the net. Both are fixed rigid convex proxies; concavities and inflatable
deformation are not modeled. The original splat softness and holes are retained,
and exposure is fixed. Physics alignment is independent of Gaussian appearance.

Alex's `hardware/archer_b2.yaml` remains the physical authority. No mass, motor
lag, inertia, authority factors, or controller gains are tuned for this scene.
The existing reduced thrust/drag model is not evidence of physical transfer.

```bash
# Visual inspection; Ctrl-C exits.
scripts/run_vla.sh --preview
scripts/run_vla.sh --preview --debug-collisions

# Headless contact/raycast checks and fixed-pose diagnostic views.
scripts/run_vla.sh --preview --headless --validate-physics --smoke-seconds 1 \
  --output outputs/vla_validation/scene
```

Fixed-pose inspection images are separate from flight episodes and never count
as powered-flight evidence. `physics_checks.json` reports actual unpowered
contacts with the floor and both decoration proxies and ray hits on all six net
boundaries. `composed.usda` is a diagnostic snapshot with external references;
launch through the script to apply the NuRec rendering settings.

## Recorded episodes

Recording is automatic on an arm request. Each session creates a new directory
under `outputs/vla/`; each attempt contains:

- `manifest.json`: scene/asset and firmware hashes, camera calibration, frame and time conventions.
- `telemetry.npz`: physics-step simulation and monotonic wall timestamps, position,
  WXYZ orientation, velocity, body rates, specific force, mapped RC, and actual
  Betaflight motor output. Motor commands at each post-step state were applied
  during the preceding physics step.
- `inputs.jsonl`: original received packets and reception timestamps.
- `images/*.png` and `frames.jsonl`: RGB, frame IDs, original timestamps, sensor
  optical poses, and capture durations. Encoding uses a bounded worker queue;
  any discarded frame is explicitly logged.
- `events.jsonl` and `summary.json`: arming, release, collisions, termination and
  recording errors. An unsuccessful arm request can produce an empty episode;
  it is not a usable flight demonstration.

Raw pose and velocity histories support future body-relative waypoint labels.
No waypoints, task instructions, VLA labels, or model training are generated yet.
Use simulation time for future trajectory offsets, and retain wall time to assess
real-time behavior. Firmware exchange is asynchronous; this is not lockstep.

```bash
UV_CACHE_DIR=/tmp/uv-cache MPLCONFIGDIR=/tmp/vla-matplotlib \
uv run --no-project \
  --python "${ISAAC_PYTHON:-vendor/env_isaaclab5/bin/python}" \
  python -m drone_vla.inspect outputs/vla/SESSION/episode_000000
```

This checks frame/state joins, poses and timestamps, and writes `validation.json`
and `inspection.png` with the trajectory and sampled frames. Images remain at
their original times; no synthetic constant-frame-rate video is substituted.
Capture duration is not a measurement of end-to-end display latency.
The initial demonstration montage cut directly between four separate attempts,
including resets to the spawn pose. Those cuts must not be interpreted as motion
within a flight. At 4× slow playback the original 15 fps stream has only about
3.75 distinct frames/s. Use one uninterrupted episode at recorded wall-time speed
to judge continuity; do not use interpolated frames as simulation evidence.

## Reproducible dependencies and checks

The ignored `external/flightstack` checkout is pinned to
`ecbb2fbafef81b77d2a97181a1086f71267ffbb9`. Betaflight 4.4.3 is commit
`738127e7e11da587f63b9531ec732a37bdb436b0`, built with that flightstack's existing
SITL TCP/UART and barometer patches. No physical FC is accessed. Existing sibling
checkouts and the Isaac environment are preserved.
The 3DGRUT exporter used for the composite is pinned to commit
`bb203b1fa990e044412396483d4dbc1f3164ae02`. Its [NuRec export
documentation](https://github.com/nv-tlabs/3dgrut/blob/main/threedgrut/export/README.md)
describes the compatible format; the compatibility workaround above was verified
locally with rendered views and physical contact tests.

```bash
RUN_VLA_GPU=1 UV_CACHE_DIR=/tmp/uv-cache \
uv run --no-project --with pytest \
  --python "${ISAAC_PYTHON:-vendor/env_isaaclab5/bin/python}" \
  python -m pytest tests/vla/test_collection.py -q
```

Check asset relocation and rebuild equivalence in the isolated export environment:

```bash
RUN_SPLAT_REBUILD=1 UV_CACHE_DIR=/tmp/uv-cache \
uv run --project tools/splat_export --locked --with pytest \
  python -m pytest tests/vla/test_assets.py -q
```

The flight checks use actual GPU rendering and SITL; the asset checks use CPU
export and standalone USD. Skipping flight checks does not establish
flight readiness. Human piloting quality, sustained performance over long flights,
and precise visual net alignment need operator validation.

The versioned asset bundle passed both CPU portability/rebuild checks and both
GPU flight checks. A separate checkout of the staged files also passed checksum
and USD dependency checks; ten staged LFS pointers matched the bundle manifest.

On this workstation, the combined-scene checks passed on 2026-11-04: two GPU
integration tests plus all 17 existing flightstack tests, including SITL signal
shutdown. Three short powered arm/fly/disarm/reset cycles, positive roll response,
a terminal ceiling-boundary collision, and RC-loss disarming were exercised.
Four nonempty episodes passed state/frame/optical-pose validation with no encoder
drops or recording errors. Evidence is under `outputs/vla_validation/final`.
The desktop viewer also completed scene loading, rendered inspection views, and
contact checks successfully (`outputs/vla_validation/desktop`). Its first launch
downloaded missing extensions into the existing Isaac 5.1 extension cache.

The short recorded flights delivered approximately 15 RGB frames/s, with
18–21 ms 95th-percentile capture duration. Physics advanced at only
**0.46–0.63× wall-clock speed** with the current synchronous render loop.
Betaflight runs against wall time, so these recordings do **not** establish
real-time control fidelity. End-to-end input/display latency and human piloting
remain unmeasured. Use these as simulator bring-up recordings; review timing and
net alignment before collecting a training dataset.
