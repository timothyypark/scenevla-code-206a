# Synthetic collection verification — 2026-11-12

The camera-only implementation was qualified against the actual nighttime splat
scene and the existing fixed stacked gates on `feature/vla-configurable-pvc-gates`.
The dog/dinosaur capped assets, source gate USD, physical plant and gate appearance
were not changed by this feature.

## Evidence

- [Offline preview screenshot](evidence/synthetic/preview.png).
- [Clean recorded approach to the upper opening](evidence/synthetic/upper_gate_approach.png).
- [39-second lower-then-upper review video](evidence/synthetic/lower_then_upper.mp4),
  derived from recorded PNGs and stored through Git LFS.
- [100-seed sweep](evidence/synthetic/seed_sweep.json).
- [Per-episode qualification](evidence/synthetic/qualification.json).
- [Measured performance](evidence/synthetic/performance.json).

Full local recordings are under
`outputs/synthetic/gpu-tests/test_multi_episode_camera_only0/`; the forward batch's
`lower_then_upper_False/preview.html` provides interactive route/RGB replay.
These approximately 2 GB of raw recordings are intentionally outside source
control. The review video, representative frames, summaries and test reports
are versioned evidence.

## Results

The CPU integration suite passed 33 cases covering actual USD layout/geometry,
lower/upper and reverse/repeated passages, coarse swept crossings, wrong order,
collision boundaries, stable gate numbers, finite failed-generation budgets,
analytic translation/rotation derivatives, reproducible trajectory bytes,
bounded encoder backpressure, writer failure, raw corruption and annotation
validation. The 100-seed sweep accepted all 50 forward and all 50 reverse/revisit
candidates without a rejected attempt. Mean position standard deviation across
normalized trajectories was 0.0516 m and 0.0662 m respectively.

The real Isaac qualification produced five forward episodes, five reverse/revisit
episodes and one continuous 73.733-second recording. All 11 passed recorded-state
clearance, motion, passage order, calibration, image decoding, integrity and exact
tick-linkage checks: **6,941 images, 55,451 states, 462 simulated seconds, zero dropped
frames**. Partial episodes were quarantined and regenerated; completed resume
left raw-image timestamps unchanged. A fresh CPU inspection also checked all 11
recordings after the final inspector changes and validated external manual labels.

The offline preview was opened in an isolated headless Chrome session. It displayed
gate/opening labels, route visits, calibrated camera frustum, time controls and
recorded RGB without fetching external scripts. The stored screenshot and review
video are from the actual qualification recordings, not generated mockups.

Four existing GPU regressions also passed: repeated manual flight/collision/reset
recording, configurable pilot optics and three-axis response, and both normal and
collision-guide gate render/PhysX tests. The known-view gate tests use projected
collider masks and recorded optical poses/intrinsics. Background relighting p99
was 1 RGB level for both gates, while gate self-shadow differences exceeded 3 RGB
levels. The source gate USD retained SHA-256
`4116d802921f2beff562c14d287838cf3c29bd5e82b40e3dc21d6363a3af0260`.
See [gate render measurements](evidence/synthetic/gate_views.json),
[CPU test report](evidence/synthetic/cpu.xml),
[seed report](evidence/synthetic/seeds.xml),
[collection report](evidence/synthetic/gpu.xml) and
[regression report](evidence/synthetic/regression.xml).

The real-runtime [exit-status regression](evidence/synthetic/exit.xml) also passed:
successful collection and completed resume return zero, while a duplicate collect
without `--resume` returns nonzero even with an older completion file present.
This uses a fresh parent/worker token because Kit's immediate shutdown can otherwise
mask exceptions. Formatting, Ruff lint and `ty` checks passed on the changed Python
scope using the installed runtime and its USD/Isaac search paths.

## Performance and limits

Hardware: RTX 4090 Laptop GPU, 16 GB VRAM. Runtime: installed Isaac Sim 5.1 /
Isaac Lab 2.3.1, CPU SimulationContext and GPU RTX/NuRec rendering. No competing
compute workload was present when qualification started; desktop graphics remained
running. Settings stayed at 640×360 RGB, 15 Hz capture, 120 Hz state, with the
existing scene lighting and material overrides.

| Measurement | Observed |
| --- | ---: |
| Recording-loop simulation/wall ratio | 2.06–3.85× |
| Capture/readback p50 / p95 | 16.5 / 29.6 ms |
| PNG encode/write p50 / p95 | 22.2 / 42.8 ms |
| Peak process RSS | 5,421 MiB |
| Sampled peak process GPU memory | 2,427 MiB |
| Maximum image queue occupancy | 8 of 8 |
| Storage per simulated minute | 256 MB |
| Full 11-episode qualification wall time | 390 s |

Recording-loop ratios include writer drain and exclude startup, scene composition,
warm-up and post-recording inspection. The 390 s test includes collection,
inspection and an extra completed-resume invocation; it is not a pure rendering
benchmark. GPU memory was sampled at 1 Hz during the reverse and sustained/resume
runs, so 2,427 MiB is an observed sampled peak, not an allocation-level maximum.
The continuous recording had 8,849 states in nine bounded chunks and 1,107 PNGs;
its peak RSS was 5,358 MiB. PNG queue backpressure occurred and preserved all
frames. Neither a real-time deadline nor bit-identical renderer output is promised.

The conservative collider/net model is the clearance authority. It does not prove
clearance from every unmodeled visible splat. Routes are C2 stop-to-stop quintic
segments with a continuous gate traversal, not drone racing dynamics. The camera
mount is co-located with the rig and fixed in this schema. Sixteen warm-up renders
are used per episode; actual optical transforms are checked at every capture.
Manual RGB review and reset runs found no visible prior-episode contamination;
pixel-identical temporal reset across GPU/driver versions is not claimed.

See the [runbook](synthetic_collection.md) for commands, dataset conventions,
manual labels, recovery behavior and the optional-dynamics boundary.
