# AIGP empirical validation campaign

Started **2026-09-20 09:08:30 UTC**; eight-hour deadline
**2026-09-20 17:08:30 UTC**. Branch: `aigp`; starting commit: `e08c3a6`.
Source recordings: `/home/ckwolfe/AIGP/ROSBAGS`.
Machine-readable experiment state and large outputs live in
`logs/validation_20260920_090830/` (ignored by Git).

## Objective and acceptance

Build and empirically validate a stable SITL-backed training path for zero-shot
sim-to-real research. A training run, passing simulator tests, or matching a map
file does not itself establish real-flight transfer. Keep empirical results,
assumptions, and missing evidence distinct. Do not operate hardware.

Priorities, in order:

1. Audit source integrity, clocks, frames, motor order, and available signals.
2. Establish the physical course contract from the handoff, then validate the
   corresponding simulated crossing and collision geometry.
3. Evaluate physical dynamics and sensor-delivery models on declared held-out
   recordings. Separate physical-airframe evidence from competition-sim fits.
4. Validate Betaflight 4.4.3 SITL coupling, bounded responses, timing behavior,
   resets, stale-command handling, and repeatability.
5. Run training and held-out evaluation through the same action/observation
   contract. Change priors or DR only with recorded evidence.
6. Commit coherent changes, maintain this log, and leave reproducible commands
   and results with explicit unresolved limitations.

## Work log

- 09:08 UTC: started the eight-hour campaign. Sixteen primary MCAP recordings
  occupy approximately 113 GB. Several recordings have missing footers or
  metadata; source files remain immutable. About 85 GB of disk space is free.
- Initial inspection: newer bags and loaded blackboxes contain evidence absent
  from the previous branch setup. A sibling numerical-simulator worktree has
  useful analysis and SITL adapters, but also extensive unrelated uncommitted
  work; consume through explicit interfaces and record source hashes.
- Initial contradiction: the handoff interpretation in the numerical simulator
  treats the upper/lower stacked openings as alternatives, while the inherited
  Isaac pilot requires both. The previous branch note establishes agreement with
  that pilot, not correctness of the physical race rules. Resolve from sources.
- Initial contradiction: the props-off motor time constants near 0.13 s differ
  greatly from the loaded blackbox evidence (millisecond scale). Verify units,
  sample clocks, filtering, excitation and airframe provenance before fitting.

## Experiment register

Results will be entered as experiments finish. Failed experiments and rejected
models remain recorded; held-out data must not silently become training data.
