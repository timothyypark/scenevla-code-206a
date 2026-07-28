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
the map error stops being a question. Implemented in
`utils/procedural_track.py` (`sample_tracks`, pure tensor work, no Isaac) and
applied per environment at every reset by `mdp.events.sample_procedural_track`:

| per-leg quantity | mean | std | min | max |
|---|---|---|---|---|
| length (m) | 12.66 | 5.37 | 6.33 | 25.87 |
| climb (m) | +1.72 | 1.71 | -0.53 | +5.72 |
| turn (deg) | 0.2 signed / 29.9 abs | 37.7 / 23.0 | -80.0 | +68.2 |

17 gates, monotone climb (+30.1 m over 212.6 m), point-to-point, turn signs
balanced 8 left / 8 right.

## Observation (33 dims)

`gravity_b (3) | gyro_b (3) | vel_b (3) | target gate as 4 image corners,
(u, v, visible) each (12) | next gate, same (12)`.

Gravity replaces the rotation matrix because a rotation matrix carries yaw and
yaw needs a datum; gravity is gravity everywhere and roll/pitch is all a rate
controller needs. Heading is implicit in where the gate is.

The corners are normalized image coordinates through a virtual pinhole at the
drone root (`mdp.gate_corners_image`, 640x360, fx=fy=320, 20 deg up-tilt; no
renderer), not metric body-frame points, because that is what survives the
close-in PnP dropout. Corners outside the frame keep a clamped `(u, v)` on the
border they left by — what the real detector reports when it clips its quad —
and only lose their visibility flag. Detector noise is in the term: bearing as
one small rotation of the whole quad (1.5 mrad under 20 m, 32 mrad beyond),
apparent size as a scale about the quad's centre (1.2% / 7.5%).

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
* Observation normalization on — body velocity reaches 14.8 m/s on the measured
  laps, into a network initialized for O(1) inputs.
* The image-corner observation, with its detector noise model (above).
* The config zoo is gone. Fourteen `DroneRacerEnvCfg_Q2_*` classes expressing
  one task with knobs, plus the `_set_dr_stage` / `_set_gate_dr` /
  `_use_team1_initialization` staging helpers that existed to service them, are
  now one training task (`Isaac-Drone-Racer-Q2-v11`) and one eval task
  (`-Play-v11`): one observation, one reward, one plant.
* The GRU is gone with them. It answered a premise the eleven laps refute —
  detections are present 99.4% of frames, longest gap 0.13 s — so the Q2 runner
  is team1's feed-forward 3x512 MLP.

## Not yet done

1. Wire `sample_procedural_track` into the training task (eval keeps
   `tracks/q2_17gate_msam.yaml`, the best guess at the real course).
2. The two detector effects not yet modeled: the clipped-quad range dropout
   (moot while the observation carries no range) and corner identity jumps.
3. Export + deploy adapter in the qualifier repo, consuming corners + AHRS only.

## Reference numbers to judge against

team1's committed wandb (`scripts/wandb/goat-run-3-512-13.30/`): 3.5 gates at
**16 M frames**, 5.1 gates at 40 M, 0.968 success at 581 M after a 228 M warm
start (14.5 h). The claim of "2-3 hours from scratch" is not supported by their
own logs — but 3.5 gates by 16 M frames is, and that is the bar.

## The zero-gate run, and what it was — Q2-v11, 16384 envs

At iteration 41 `Episode_Reward/gate` was **exactly 0.0000** — not small, zero —
with `flyaway` (>50 m from the target gate) taking 50% of episodes, `floor` 27%,
and a mean episode of 240 steps. A random policy spawning 1.5 m in front of a
gate stumbles through one occasionally, so zero was a signal, not slow learning.

`scripts/check_q2_spawn_geometry.py` separates the three places it could come
from without training anything: (A) how far the spawn is from the gate it will
be scored on, (B) which way it faces and which side of the plane it is on, and
(C) whether a drone carried kinematically down the gate's own axis, through the
centre of the opening, is credited. It found two independent geometric faults; a
third, in the learning setup rather than the geometry, came out of a parallel
review of the racing literature.

**The credited opening was not the gate.** `grand_prix_gate.usda` anchors its
prim at the frame bottom and its side bars span z ∈ [0.61, 2.11], so the flyable
opening is centred 1.36 m above the prim origin — which is what
`gate_center_z_offset` is for and what every other task sets it to. Q2 set it to
**0.0**, to absorb a disagreement about what the MegaSaM map's z means. That put
the credited 1.5 m box at the prim origin, straddling the solid bottom bar
(z ∈ [0, 0.61], the full width of the frame): the only creditable path through
the box was UNDER the gate, and the lineup spawn aimed every single episode at
the bar. Check C measured it directly — 0% credited, and the sweep terminated on
`collision`. A map-convention question is answered in the map; the invariant the
task cannot break is that the credited opening IS the physical one.

**The replay buffer described a course that no longer existed.** With
`sample_procedural_track` the whole track is resampled at every reset, but the
buffer banked states as map positions and replayed them as map positions. A
state earned at gate 7 of one course, replayed into an environment that had just
drawn a different course, is an arbitrary point in space tens of metres from
*its* gate 7 — a flyaway on the episode's first step. `replay_buffer_frac` is
0.5 and flyaway was 50% of episodes, which is the whole coincidence. States are
now stored in the target gate's own frame ("1.2 m short, 3 m/s down the axis"),
which mentions the course nowhere and so survives the rebuild.

A third, latent: `prev_robot_pos_w` aliased the live root-pose buffer instead of
copying it. Harmless while only the sim writes that buffer, fatal for anything
that teleports the drone — which is what check C does.

**And the critic was as blind as the actor.** `Q2RunnerCfg.obs_groups` pointed
both sets at `["policy"]`, so the value function was asked to predict the return
of a state the 33 egocentric dims do not identify — a metre short of a gate and
a metre past it look alike, so they get one value and the advantage estimate is
noise. This is the most reproduced negative result in the racing literature
(Geles et al., RSS 2024, Table I: 0.00% success symmetric on all three tracks
against 93.75-100% asymmetric, reward flat for 400 M steps; Xing et al., CoRL
2024: 0% from scratch on corner observations). It is not what made the counter
read zero — a pass is counted by geometry, not by the critic, and check C
measured 0% credit for a perfect fly-through before any of this — but it is what
would have kept the number at zero after the geometry was fixed. The critic now
reads its own privileged group (`ObservationsCfg.CriticCfg`): metric pose in the
target gate's frame, the look-ahead gate in that frame, map position and clean
velocities, all noise-free. The actor is untouched.

The reset ordering, incidentally, was never the problem: IsaacLab's `_reset_idx`
runs `event_manager.apply(mode="reset")` before `command_manager.reset()`, so
the track is rebuilt before the spawn reads it.
