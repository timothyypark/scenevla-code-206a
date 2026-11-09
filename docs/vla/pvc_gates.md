# Static stacked PVC gates

**Status: CPU/OpenUSD implementation verified; Isaac, PhysX and GPU verification
deferred because the GPU is occupied.** This is not a new pilot-readiness claim.
The existing performance and human-transmitter acceptance blockers still apply.
Results and exact geometry are in [pvc_cpu_validation.json](pvc_cpu_validation.json).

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

The YAML requires schema `pvc_gate_layout_v1`, scene `nighttime_net`, the relative
repository-owned `asset_root`, the five clearance settings, and a `gates` list.
Every entry has a unique safe USD identifier, type `stacked_single_gate`, three
finite numeric position values, finite yaw and a strict boolean `enabled`.
Unknown fields, scale injections, duplicate IDs and asset-root escapes are rejected.
Disabled entries are retained as provenance and omitted from the stage.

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

## Isaac commands — deferred, do not run while GPU is occupied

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
The existing stop/reset/watchdog behavior is retained and awaits GPU regression.

`--validate-physics` still runs the existing net/decoration diagnostics. **Dedicated
gate PhysX passage/impact tests are not yet implemented or executed**; do not treat
that flag or CPU geometry checks as proof of physical gate collisions.

When the GPU is available, finish these checks:

1. Add and run gate-specific PhysX rays, dynamic pipe/connector impacts, and full
   Archer passage through both levels; confirm static gates do not move.
2. Run a firmware-driven gate contact, confirm disarm, reset, unchanged gate poses
   and correct recorded metadata. Verify the rendered PVC and collider overlay.
3. Re-run existing `test_collection.py` and `test_pilot_gpu.py` with their opt-in GPU
   flag; retain no-layout regression evidence. Human transmitter acceptance remains
   separate from automated RC tests.
4. Run matched performance measurements, sequentially, on the same device/cadence:

Use the normal Isaac Python via `uv run` for these future GPU benchmarks. Compare real-time factor,
render/physics p95, `contact_s` (contact polling plus net-envelope check), input/motor
age, frame drops and memory. The existing ~0.479× baseline is not fixed by adding
gates, and the new layer has no measured runtime overhead yet.

```bash
# These commands launch Isaac/GPU; they were NOT run in this CPU-only delivery.
UV_CACHE_DIR=/tmp/uv-cache uv run --no-project \
  --python ../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python \
  python -m drone_vla.benchmark --output outputs/vla_validation/pvc_no_gates

UV_CACHE_DIR=/tmp/uv-cache uv run --no-project \
  --python ../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python \
  python -m drone_vla.benchmark --output outputs/vla_validation/pvc_two_gates \
  --gate-layout configs/vla/gate_layouts/nighttime_pvc_practice.yaml
```

## Current verification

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
reports are under `outputs/vla_validation/pvc_cpu/` locally. Runtime readiness and
the pending work above remain explicitly unverified.

After pushing implementation commit `3b667955e2e0fa9ec78b5a6c251371269d0e76fb`, a
fresh shallow remote checkout fetched just the new asset through Git LFS. Its
964,716-byte payload matched the source SHA-256, opened with 21 colliders, and
resolved without external dependencies. This check used CPU/OpenUSD only.
