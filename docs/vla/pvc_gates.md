# Static stacked PVC gates

**Status: CPU/OpenUSD, Isaac/PhysX, GPU rendering and automated firmware integration
verified.** This is not a human pilot-readiness claim. Physical transmitter,
uninterrupted flight and external display-latency acceptance remain outstanding. Runtime evidence and performance
results are in [pvc_gpu_validation.json](pvc_gpu_validation.json); original geometry
and CPU-only delivery evidence remain in [pvc_cpu_validation.json](pvc_cpu_validation.json).

Only `stacked_single_gate` is supported. The team-authored source asset was copied
unchanged from `timothyypark/drone-vla-sim` commit
`f4bd05b20b994b35ebf39ed506de2ae1bdd64571`. Its original Git blob, SHA-256, size and
authorship are recorded in [SOURCE.json](../../assets/gates/pvc/SOURCE.json).
No source drone/controller implementation was imported. The gate USD is distributed
through the repository's existing Git LFS policy; it has no external dependencies.

The gate is **1.2192 m wide × 0.600 m deep × 2.398 m tall**, at scale 1. Its
21 static colliders comprise 15 cylinders and six convex connector meshes. Both
levels have a clear authored corridor approximately **1.0788 × 1.0788 m**, centered
at Z = 0.6096 and 1.7884 m. There is no collider enclosing an entire aperture.
Embedded white PVC materials and the authored contact offsets are preserved.

## Fixed configuration

The initial arrangement was sampled once with seed 42, validated, then saved as
explicit poses in [nighttime_pvc_practice.yaml](../../configs/vla/gate_layouts/nighttime_pvc_practice.yaml):

| ID | Position X/Y/Z (m) | Yaw (degrees) |
| --- | --- | ---: |
| stacked_01 | −0.2793, −0.6399, 0 | 153.64 |
| stacked_02 | −1.0361, 1.3473, 0 | 58.20 |

![CPU projection of the shipped static layout](pvc_layout.svg)

The diagram shows the shipped YAML, not a rendered Isaac view. Later edited layouts
need their own inspection. Dashed regions are the conservative swept drone envelope
for a straight passage; upper and lower openings share the same XY footprint.

**Nothing is sampled at startup, during flight, or on reset.** Editing `generation`
metadata does not alter poses; it records the initial sampling provenance only.
To reposition gates, edit `position_m` and `yaw_deg`, then restart. To change the
count, add/remove entries or change `enabled`; there is no hard-coded two-gate limit.
The original scene JSON and the baked NuRec asset remain unchanged, so no splat
rebuild is needed. Omitting `--gate-layout` retains the original no-gate scene.

Gate local +Y is the passage direction; local X spans its width and Z is up.
Yaw 0 points the passage toward world +Y; yaw −90 points it toward world +X.
Every gate's feet must remain at Z = 0. Scale, pitch/roll, floating gates and other
gate types are deliberately unsupported in this version.

The YAML requires schema `pvc_gate_layout_v2`, scene `nighttime_net`, the relative
repository-owned `asset_root`, the five clearance settings, and a `gates` list.
Every entry has a unique safe USD identifier, a stable positive integer `number`,
type `stacked_single_gate`, three
finite numeric position values, finite yaw and a strict boolean `enabled`.
Unknown fields, scale injections, duplicate IDs and asset-root escapes are rejected.
Disabled entries are retained as provenance and omitted from the stage. Numbers
must be unique even across disabled entries. Reordering the list does not renumber
gates. Numbers appear in the synthetic route preview, not in recorded RGB.

## CPU checks available now

`run_vla_cpu.sh` uses the existing Isaac Python installation's OpenUSD libraries,
without starting Isaac/Kit. It hides CUDA devices. It does not install or migrate
the simulator runtime. Use it with `-m`, `-c`, or a Python script filename.

```bash
scripts/run_vla_cpu.sh -m drone_vla.gates check \
  --layout configs/vla/gate_layouts/nighttime_pvc_practice.yaml \
  --report outputs/vla_validation/pvc_layout.json

scripts/run_vla_cpu.sh -m pytest tests/vla/test_gate_layout.py -q
```

To explicitly create a different configuration by random sampling:

```bash
scripts/run_vla_cpu.sh -m drone_vla.gates generate \
  --layout configs/vla/gate_layouts/my_new_layout.yaml --count 2 --seed 123
```

The generator requires a **new filename**, samples only on this explicit command,
and writes resolved positions/yaws. It never overwrites an existing layout or
mutates one during launch. Sampling is bounded; failure leaves no output file and
reports the last rejected gate/object. Failure to find a layout is not a proof that
none exists. Use a different seed or request fewer gates, rather than silently
shrinking assets or removing collisions. Future launches still require selecting
the resulting config explicitly.

## What clearance means

The shipped configuration uses 0.15 m net-wall/ceiling margin, 0.10 m clearance
between static objects, and 0.30 m from the spawned Archer collision envelope.
Feet may touch the floor. The net remains the existing approximate rectangle:
5.629 × 4.953 × 3.376 m; its visible splat alignment is not survey-grade.

Both openings are checked for a **level, passage-aligned Archer envelope** measuring
0.422 × 0.486 × 0.20 m, inflated by 0.10 m on each side. The center path extends
0.50 m beyond each end of the source flight corridor; the body extent and margin
are included beyond those endpoints. No banked flight, turning radius, route from
spawn, or autonomous trajectory is certified.

Checks use the actual referenced collision mesh vertices and conservative cylinder
boxes, transformed into world/gate coordinates. They verify every gate and passage
against the net, transformed dog/dinosaur proxies and all other gates. Source
colliders are also checked against each opening's full swept envelope. Reported
separations are **lower bounds from enclosing boxes**, not exact mesh distances.
This can reject a valid tight layout; it does not declare a blocked full-body path
safe merely because its center ray is clear. The configured object clearance applies
between static solids; passage clearance is separately included in the swept body.

The CPU check and Isaac launcher share `Scene.compose_geometry()`. With a layout,
the launcher first runs CPU validation before starting Kit, then validates the
actual composed USD stage again before RC readiness. Gates are references under
`/World/PVCGates/<id>`; their source USDs remain unchanged. Debug mode reveals
collision guides and makes their purpose renderable without toggling collision.

## Isaac commands

```bash
scripts/run_vla.sh --preview --debug-collisions \
  --gate-layout configs/vla/gate_layouts/nighttime_pvc_practice.yaml

scripts/run_vla.sh --control-source hid --pilot-camera --uptilt 20 \
  --gate-layout configs/vla/gate_layouts/nighttime_pvc_practice.yaml
```

The existing HID/calibration workflow is unchanged. Gates are static across episode
resets. `gate_layout.json` in each session and `gate_layout` in each episode manifest
contain the YAML/hash, source/hash, IDs, poses, bounds and passage checks. No-layout
runs record an empty gate report. Collision events explicitly report object identity
as `unknown` when the current contact sensor supplies force without a collider path.
The existing stop/reset/watchdog behavior passed the GPU regression suite.

`--validate-physics` runs the original net/decoration diagnostics plus gate checks
when a layout is selected. These include PhysX rays through every opening and into
uprights, the shared middle rail and connectors. The **actual Archer compound body**
travels from local Y = −0.8 to +0.8 m through both levels of each placed gate without
contact. Separate trajectories target the frame and must produce nonzero contact
before crossing its plane. All gate transforms must remain unchanged after impacts
and resets. Gravity is temporarily disabled for these unpowered straight-line
diagnostics and restored afterward; they do not demonstrate controlled flight.

```bash
scripts/run_vla.sh --headless --preview --validate-physics --smoke-seconds 1 \
  --gate-layout configs/vla/gate_layouts/nighttime_pvc_practice.yaml

RUN_VLA_GPU=1 UV_CACHE_DIR=/tmp/uv-cache uv run --no-project \
  --python ../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python \
  python -m pytest tests/vla/test_gate_scene.py -q
```

The integration suite runs both normal rendering and `--debug-collisions`. Its
separate test-only elevated fixture releases the Archer at low throttle above the
first gate's middle rail, with normal gravity and actual Betaflight. Two contacts
must end/disarm episodes; resets must preserve both gate transforms. Recordings
are validated for images, poses, source/layout hashes and physical contact events.
The fixture and its scope are explicit in episode metadata; production spawn and
flight controls are unchanged. This is contact-handling evidence, not a manual
gate traversal or human transmitter acceptance.

Inspection snapshots include camera pose/intrinsics and projected collider bounds.
The render comparison hides each gate's Imageable placement, keeping the camera
fixed, and requires more than 1,000 pixels to change by over 20 RGB levels. Camera
poses must match the physical mount within 1 mm/matrix tolerance. This verifies
visibility and pose labeling, not photometric calibration or survey-grade alignment
with the photographed net. The original images below predate the gate-only dome
light and show gray PVC. The source material, exposure and splats remain unchanged;
the current lighting and composed material finishes are described below.

![First stacked gate with projected collision geometry](evidence/pvc/stacked_01_colliders.png)
![Second stacked gate with projected collision geometry](evidence/pvc/stacked_02_colliders.png)

`gate_layout.json` remains a CPU geometry report; its `isaac_runtime_verified: false`
does not assert that a runtime test was run for that particular session. The explicit
`physics_checks.json`, `gate_views.json` and test reports hold the runtime evidence.

## Gate lighting and PVC finishes

The scene uses a weak dome fill (USD intensity 850) and one 1.5 × 1.5 m
ceiling panel (`UsdLux.RectLight`, intensity 8000) per enabled gate, grouped at
`/World/PVCGateLight`. Panels sit at world Z=3.15 m with world XY offsets
(+0.8, -0.8) m from their gate. All lights have color (1, 0.99, 0.97), default
exposure 0, and `visibleInPrimaryRay=false`. These are artistic scene settings,
not measured luminaire output. The room's global exposure is unchanged.

The dome is linked to the gates and has shadows disabled, providing ambient
fill. Each panel's `lightLink` and `shadowLink` collections include only its own
gate, with `includeRoot=false` and `expandPrims`. Pipes and connectors therefore
cast shadows on their own gate, without lighting or casting new shadows on the
room, decorations, drone, net, or other gates. The splatted roof does not block
these isolated panel lights.

The composed scene overrides the source WhitePVC shader with diffuse color
(0.86, 0.865, 0.84) and roughness 0.45. Connectors bind a separate ConnectorPVC
material with color (0.80, 0.805, 0.78) and roughness 0.58. Both retain nonmetallic
PVC with IOR 1.54 and no emission. Colors are linear shader inputs, not 8-bit
image values. These modest, deterministic finish differences stay fixed across
runs. No texture downloads, random noise, or splat rebuild are needed. The
team-authored USD and its LFS checksum remain unchanged.

Layout evidence and episode manifests include the actual composed light
transforms, dimensions, links, shadow settings and material colors/roughness.
No lights or material overrides are created without enabled gates.

The inspection diagnostic captures lights on/off, panel shadows on/off, and
lights on/off with all gates hidden. It records gate brightness distribution
and shadow differences, plus changes outside projected gate bounds. Normal-mode
integration checks bound background changes, reject clipped/flat gate shading,
and exercise actual PhysX passage and impacts. Small temporal/filtering changes
are allowed; pixel-identical output is not claimed.

The earlier uniform 3000-intensity dome made both gates nearly uniform white
(median RGB 216/217/214). Its images and verification remain in
`evidence/gate_light/` as historical evidence. The softer lighting and material
comparison is recorded separately in `evidence/gate_shading/`.

The 2026-11-12 normal-mode renders have median RGB 183/184/180 and 185/185/181.
Their gate p10-to-p90 channel-averaged ranges are 38 and 51 levels, respectively;
turning panel shadows off changes gate pixels by 3.68 and 3.33 levels on average.
With gates hidden, light-on/off background differences average 0.172/0.156 levels
(p99 1). Outside projected gate bounds they average 0.422/0.437 (p99 4/5).
All 24 CPU/OpenUSD cases and both normal/debug Isaac integration cases passed.
Ruff formatting/checks and ty passed on the changed code. Source USD SHA-256
remains `4116d802921f2beff562c14d287838cf3c29bd5e82b40e3dc21d6363a3af0260`.
These are fixed-view render checks, not a new flight-throughput benchmark.

![Softly shaded PVC gate](evidence/gate_shading/stacked_01.png)
![Pipe and connector finish detail](evidence/gate_shading/stacked_01_detail.png)

[Second gate](evidence/gate_shading/stacked_02.png) ·
[Panel shadows disabled for comparison](evidence/gate_shading/stacked_01_shadows_off.png) ·
[Measurements](evidence/gate_shading/views.json)

Use the normal Isaac Python via `uv run` for GPU benchmarks. Compare real-time factor,
render/physics p95, `contact_s` (contact polling plus net-envelope check), input/motor
age, frame drops and memory. Run the pair sequentially with the same camera, device
and cadence. These measurements do not replace uninterrupted human-flight acceptance.

```bash
# These commands launch Isaac/GPU. The recorded pair uses the defaults shown here.
UV_CACHE_DIR=/tmp/uv-cache uv run --no-project \
  --python ../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python \
  python -m drone_vla.benchmark --output outputs/vla_validation/pvc_no_gates

UV_CACHE_DIR=/tmp/uv-cache uv run --no-project \
  --python ../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python \
  python -m drone_vla.benchmark --output outputs/vla_validation/pvc_two_gates \
  --gate-layout configs/vla/gate_layouts/nighttime_pvc_practice.yaml
```

## Original CPU delivery

On 2026-11-08: **24 new gate integration cases passed**, plus **24 CPU regression
cases passed**. Three opt-in tests were skipped: two SITL process tests and one
splat rebuild. No Isaac application or GPU tests were started. Ruff formatting,
Ruff checks and ty cover the changed scope. The source validator's
`Stage.GetCompositionErrors()` call is unavailable in the bundled USD build; the
new checker uses supported composition/dependency/material/geometry APIs instead.

The CPU suite checks real USD references, all gate material bindings at source,
relocated self-contained assets, YAML rejections, yaw conventions, full-envelope
blockage, debug collisions, no-gate/empty/disabled equivalence, reproducible explicit
generation, overwrite refusal and actual episode-manifest serialization. Raw test
reports are under `outputs/vla_validation/pvc_cpu/` locally. The runtime checks
described above were performed later, after the GPU became available.

After pushing implementation commit `3b667955e2e0fa9ec78b5a6c251371269d0e76fb`, a
fresh shallow remote checkout fetched just the new asset through Git LFS. Its
964,716-byte payload matched the source SHA-256, opened with 21 colliders, and
resolved without external dependencies. This check used CPU/OpenUSD only.

## GPU verification results — 2026-11-08

This section's benchmark and images record the original object assets at `638b66b`.
The subsequently activated 50k-capped dog/dinosaur were revalidated with this same
gate layout; see [capped-object verification](capped_objects.md) for current assets.

**59 distinct integration cases passed.** The recorded suites cover 18 original
flight/firmware/flightstack cases, 36 CPU/OpenUSD/input cases, the splat rebuild,
the SDL virtual transmitter and three new gate runtime cases. Three USD cases
skipped by the plain Isaac interpreter passed in the OpenUSD wrapper; the optional
rebuild skipped there passed separately in the locked export environment. No case
in these selected suites remains untested. Ruff formatting/checks and ty passed.
JUnit reports and inspection overlays are committed under [evidence/pvc](evidence/pvc).
Raw episodes, logs, stages and timing traces are under
`outputs/vla_validation/pvc_gpu/` locally.
The normal native Isaac window/pilot HUD also completed a three-second disarmed
startup/shutdown smoke check. An out-of-net layout was rejected by the launcher
before Kit startup or output creation.

The default lightweight runtime uses CPU PhysX with GPU RTX rendering. Both
benchmark runs used the RTX 4090 Laptop GPU (16 GB), Ryzen 9 7945HX, driver
580.159.04, Isaac Sim 5.1, the existing IsaacLab installation, 640×360 pilot camera,
90° horizontal FOV, 20° uptilt, 25 Hz display target and 15 Hz recording. Each
recorded 65 powered simulation seconds across 33 short fixed-stick flights.

| Measurement | No gates | Two gates |
| --- | ---: | ---: |
| Powered real-time factor | 0.998× | 0.999× |
| Physics step p95 | 0.966 ms | 0.987 ms |
| Render p95 | 18.291 ms | 18.331 ms |
| Contact polling + net check p95 | 0.214 ms | 0.214 ms |
| Powered input age p95 / maximum | 19.830 / 42.782 ms | 19.665 / 47.226 ms |
| Powered motor age p95 / maximum | 2.660 / 8.684 ms | 2.654 / 9.134 ms |
| Whole-session render FPS | 20.85 | 20.74 |
| Saved / dropped frames | 1,011 / 0 | 1,009 / 0 |
| Peak simulator process RSS | 5,641 MiB | 5,716 MiB |
| Sampled total GPU memory | 5,017 MiB | 4,872 MiB |

There was **no material throughput regression** in this matched pair: render p95
increased 0.2%, physics p95 increased 2.1%, and contact p95 was unchanged. All 66
benchmark episodes passed recording validation; both sessions shut down disarmed.
GPU memory includes the desktop and is sampled every five seconds; the lower
two-gate sample is not evidence that adding gates saves memory. Whole-session FPS
includes disarmed resets/episode closing; active flight status was approximately
24 FPS.

The previous ~0.479× result did not reproduce during this available-machine session.
No scheduler, physics, rendering, material, firmware or hardware tuning was made
to obtain the new numbers. Do not treat one matched pair as a fix for historical
performance variation. Both runs meet the 0.90× working real-time-factor minimum,
but their `timing_target_met` remains false because they consist of short flights,
not an uninterrupted 60-second flight. Physical USB calibration, manual gate
traversal, human acceptance and externally measured input-to-display latency still
require the operator and transmitter.
