# Q2: an egocentric, map-free policy

Branch `q2-egocentric-nomap` in this repo and in `ai-grand-prix-simulation-qualifier-2`.

## The constraint that decides everything

Online there is no localization. There is an AHRS, a gyro, and a gate detector.
Three of this project's problems are therefore the same problem: no position fix
at deploy, a track whose gate positions we are unsure of, and a MegaSaM
reconstruction that disagrees with its own demonstration rail by ~1 m in z
(measured: only 53% of 182 real crossings fall inside the opening at the best
of three competing z conventions).

All three vanish if the policy is never told where it is. A drone that only ever
sees "the gate is 6 m ahead and 2 m left" cannot be wrong about the map, because
it was never shown one.

The Q1 policy that actually flew is position-free but **not** yaw-free and not
map-free: 15 of its 27 dims sit in a world frame whose yaw must agree with the
track model, and 9 dims are static map lookups. That is the thing to improve on.

## What the 11 recorded laps actually say

Measured over 10,253 in-race frames (`data/q2data3/good_01..11`). Two of these
overturned assumptions this repo had been designed around:

* **The detector essentially never drops.** `det`/`corners` present in **99.4%**
  of frames; there are 14 blind gaps in 11 laps and the longest is **0.13 s**.
  The "1-2 s blind through every turn" premise — which is why this repo has a
  GRU — is false. There is no post-pass blindness: P(det) is flat at 0.985-1.000
  from 0 to 3 s after a gate change. **A feed-forward policy is sufficient.**
* **What drops is metric RANGE, not the gate.** `pnp` is present in only 60.9%
  of frames, and the law is apparent size, not time: P(pnp | quad clipped by the
  image border) = **0.000** (n=2990) vs 0.868 unclipped. Range dies exactly when
  the gate is close — closest range ever reported is 2.58 m, median closest
  before a pass is 3.72 m. So the drone is blind to *range* precisely during the
  final approach, and never blind to *bearing*.

Consequences for the observation: the four corners are the right primitive, and
they should be fed as **normalized image coordinates**, which are always
available, rather than as metric body-frame points, which need a PnP that fails
close-in. Apparent size already encodes range (max side x range = 880 px·m,
i.e. the 2.70 m outer frame), so nothing is lost.

Other measured envelopes, for DR and for sanity limits:

| quantity | value |
|---|---|
| speed, leg average | 7.04 m/s mean, **14.8 m/s max** (`est.v` is clamped at 8.00 — an artifact, do not use it) |
| roll | p90 44 deg, **max 74 deg** |
| body rates | p90 1.16 rad/s, max 1.62 rad/s |
| throttle | p50 0.28, max 0.65 |
| lap time | 24.8 - 34.6 s, mean 31.4 s |
| range noise | 0.8-1.6% under 20 m, **6-9%** beyond 20 m |
| corner identity jumps | 3-30% of frames depending on apparent size |

## Track: procedural, not reconstructed

Train across tracks sampled from the 11-lap leg statistics rather than on one
reconstruction, so the real course is a draw from the training distribution and
the map error stops being a question:

| per-leg quantity | mean | std | min | max |
|---|---|---|---|---|
| length (m) | 12.66 | 5.37 | 6.33 | 25.87 |
| climb (m) | +1.72 | 1.71 | -0.53 | +5.72 |
| turn (deg) | 0.2 signed / 29.9 abs | 37.7 / 23.0 | -80.0 | +68.2 |

17 gates, monotone climb (+30.1 m over 212.6 m), point-to-point, turn signs
balanced 8 left / 8 right.

## Observation (33 dims today, 8-dim image-corner variant next)

Current, on branch: `gravity_b (3) | gyro_b (3) | vel_b (3) | gate corners in
body frame (12) | next gate corners in body frame (12)`.

Gravity replaces the rotation matrix because a rotation matrix carries yaw and
yaw needs a datum; gravity is gravity everywhere and roll/pitch is all a rate
controller needs. Heading is implicit in where the gate is.

Next step, from the dropout analysis: replace the metric body-frame corners with
normalized image-plane corners (`mdp.target_gate_keypoints_2d_virtual` already
exists) so the observation matches what the detector reports and survives the
close-in PnP dropout.

## Fixed on this branch

* `gate_center_z_offset` 1.36 -> 0.0 for the MegaSaM map. The 1.36 m is correct
  for the Q1 asset (prim origin at the frame bottom) but this map's positions
  are already crossing points; the old value put the credited opening 1.36 m
  above where eleven human laps flew (5.9% of real crossings inside vs 52.9%).
* `clip_actions` False -> True, and the KL guard restored. Unclipped actions
  made a wider Gaussian free, so the entropy bonus walked the policy's log-std
  from 1.0 to **16.2** over 3213 iterations — commanding +/-150 rad/s against a
  3 rad/s envelope. Now stable at 0.6.
* Misses are no longer terminal (both student teams converged on this; team2's
  commit calls it CRUCIAL). 39% of episodes were dying on a gate-plane miss,
  each having seen ~1.5 m of track.
* Rewards scaled /10. rsl_rl has no value normalization and clips actor and
  critic gradients as one vector, so O(1e2) value targets let the critic eat the
  whole 5.0 clip budget.
* Observation normalization on — position and body-frame corners reach 181 m raw
  on a 186 m course, into a network initialized for O(1) inputs.

## Not yet done

1. Image-plane corner observation (above).
2. Procedural track generation from the leg table (`tracks/track_generator.py`).
3. Detector noise model from the tables above: range noise by distance, the
   clipped-quad range dropout, corner identity jumps.
4. Collapse the config zoo. There are fourteen `DroneRacerEnvCfg_Q2_*` classes
   expressing one task with knobs, plus `_set_dr_stage` / `_set_gate_dr` /
   `_use_team1_initialization` staging helpers that exist to service them. One
   task, one observation, one reward.
5. Export + deploy adapter in the qualifier repo, consuming corners + AHRS only.

## Reference numbers to judge against

team1's committed wandb (`scripts/wandb/goat-run-3-512-13.30/`): 3.5 gates at
**16 M frames**, 5.1 gates at 40 M, 0.968 success at 581 M after a 228 M warm
start (14.5 h). The claim of "2-3 hours from scratch" is not supported by their
own logs — but 3.5 gates by 16 M frames is, and that is the bar.
