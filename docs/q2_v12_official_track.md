# Q2 v12: the official track, and what it changes

## What was wrong with v11

`docs/q2_v11_training_failure_report.md` records a run that spent 5.4 billion
steps to plateau at about 2.1 chained gates. It lists six requirements for the
next run. This one addresses the first thing that was wrong, which the report
could not have named because it is upstream of everything it measured: **the
track was a guess.**

v11 trained on `tracks/q2_17gate_msam.yaml`, a MegaSaM reconstruction
amalgamated from eleven laps. It agreed with itself to 1.5 m mean / 3.7 m worst
across the eleven independent reconstructions, its metric scale rested on two
anchors that agreed with each other to 2% and with the older cakeflight map to
18%, and — the measurement that ended it — only 53% of 182 real human gate
crossings landed inside the opening it credited, at the best of three competing
z conventions. A 1.5 m opening cannot absorb a 1 m map error.

Because the map could not be trusted, v11 did not train on it. Every reset
sampled a **fresh procedural course** from the eleven laps' per-leg statistics,
so the real course was one draw from a distribution. That was the right hedge
against an untrustworthy map and it is pure cost against a trustworthy one:
every sample went to a course the race does not contain.

## What v12 trains on

`tracks/q2_17gate_official.yaml`, converted from the simulator's own track
configuration (payload v3391) — the same file the deployment stack localizes
against (`q2-bc-live/q2former/tracks/q2_3391.yaml`, read by
`q2former.track.Track` via each gate's `localization_center`). Not a
reconstruction. Metric ground truth.

The conversion has exactly one subtlety and it is the one that has already cost
this repo a run (commit e52a074, 1.36 m of z convention scoring zero gates):

    track_config_pos_is_bottom_middle: false

Unlike the Q1 export, `pos` is the gate's **centre**, not its frame bottom. The
gate asset anchors its prim at the frame bottom with the flyable opening 1.36 m
up, so `convert_track.py` now drops the prim by that offset — putting the
credited opening back exactly on the centre the config gives.
`scripts/check_q2_official_track.py` verifies this against the source file
rather than against the converted file, along with leg-length preservation, the
yaw round-trip, and ground clearance. It passes.

The whole course is lifted 0.841 m so gate 6, the lowest, rests its frame on
the ground plane. The lift is uniform, so relative geometry — the only thing an
egocentric policy sees — is untouched, and the pad rides it too.

Corroboration that the centre reading is right, independent of the flag: at
t=0 of `good_01` the drone sits on the pad and the detector puts gate 1 at
`(9.65, 0.05, -3.55)` in the camera frame — an elevation of 21.6° in a camera
the deployment contract tilts 20° up. That is a gate level with the drone,
which is what a 0.69 m centre means, and not what a 0.69 m frame bottom would.

Course geometry: 255 m of gate-to-gate racing line (10.8 m pad to gate 1, plus
244.3 m of legs), 203 m of it along +x, y within ±23 m, opening centres from
1.36 m to 7.05 m above ground.

## What else changed, and what deliberately did not

| | v11 | v12 |
| --- | --- | --- |
| track | MegaSaM reconstruction | official v3391 config |
| per-reset geometry | fresh procedural course | the real course, jittered ±0.4 m / ±3° |
| course scale DR | ±2% (anchor disagreement) | none — the metres are measured |
| replay-buffer BC seed | demonstration rail | none (rail is in old coordinates) |
| Station 22 slab | modeled at reconstruction coords | removed (coords no longer mean anything) |
| reward | team1 | **unchanged** |
| plant, sensors, obs, critic | | **unchanged** |

Gate jitter survives the map becoming trustworthy because it was never only
about map error: a policy that sees one layout memorises it (Green et al.
measure a policy turning right on an unseen track because its training track's
first turn was rightward). ±0.4 m laterally and ±0.25 m in z is enough that no
fixed trajectory survives and little enough that the course is still this
course.

The reward is untouched — the team1 structure works and the failure was not
there. Plant DR stays off for the reason it was turned off: thrust is the one
channel system ID could not resolve (holdout R² −2.09) and widening it made
commanded T/W non-monotonic in achieved acceleration. Sensor noise stays on,
because it is not randomization; it is what the drone's IMU and detector report.

## The gate drill

`Isaac-Drone-Racer-Q2-Gate-Drill-v1` (`scripts/train_gate_drill.sh`) is the
primitive under the course: one gate at a fresh range (4–14 m), bearing (±40°),
height (opening centre 1.36–7.06 m, the official course's own range) and yaw,
with a second gate beyond it so the observation's look-ahead half carries what
it carries in the race. Eight-second episodes, no replay buffer, no course. Everything else — observation, reward, plant, sensor
noise, action space, control rate — is identical to the course task, which is
what makes its checkpoints a valid warm start for `-v12`.

Two gates rather than one is deliberate: with a single gate the next-gate half
of the observation would be a duplicate of the target, a state the race never
produces.

## Measuring it

The failure report's first requirement was pad-start evaluation, and it is the
requirement that made the other five hard to act on: training's
`track_complete` counts episodes that *started* at a uniformly chosen gate, so
an episode beginning 1.5 m in front of gate 17 "completes the course." 14.6%
was never 14.6% of races.

`scripts/eval_pad_start.py` runs a checkpoint from the pad, at rest, with the
scaffolding off, and reports the distribution of gates reached and the lap time
of every attempt that finished:

    python scripts/eval_pad_start.py --checkpoint logs/rsl_rl/drone_racer_q2_v12/<run>/model_1200.pt
    python scripts/eval_pad_start.py --checkpoint <ckpt> --noise   # predict the live run

It scores **one attempt per environment**, frozen at that environment's first
termination. This is not a detail: an env that crashes at gate 1 resets and
starts another race inside the same 60 s window, so a running maximum over the
window reports the best of however many attempts an env managed to fit in —
which flatters exactly the policies that fail fastest. Measured both ways on
the same checkpoint, the running maximum said 4.20 gates and one-attempt said
2.03.

### The baseline to beat

The v12 warm-start checkpoint (v11's `model_2550.pt`, re-warmed), deterministic,
pad start, clean sensors, 128 attempts:

| | |
| --- | --- |
| gates reached | mean **2.03** of 17, median 2, best 10 |
| ≥ 1 gate | 100.0% |
| ≥ 2 gates | 73.4% |
| ≥ 3 gates | 12.5% |
| ≥ 5 gates | 3.9% |
| finished | none |

Every one of the 128 attempts terminated inside the window; none timed out, so
all of them crashed. Note how closely 2.03 tracks the 2.1 gates the v11 report
measured on its own scaffolded episodes — the plateau that report describes is
real, and it is not an artifact of the scaffolded metric. This is also the
reassuring reading of the v12 run's early 77% floor terminations: the same
weights, evaluated deterministically, do chain two gates on this low course, so
the floor deaths are exploration noise rather than a prior that cannot hold
altitude.

## The 12-second target

255 m of racing line in 12 s is **21.3 m/s mean along the gate polyline**. The
eleven recorded human laps average 31.4 s and the fastest is 24.8 s
(`good_11`), so the target is 2.1× the best human lap. It is not out of reach
for a T/W 3.6 airframe — the identified plant reaches it — but note that
nothing in the current reward asks for it beyond the −0.005/step living
penalty. Chaining 17 gates comes first; if the policy chains them and laps at
20 s, the lever to reach for is the time pressure, not the gate reward.

## What the deployed policy will not have

`scripts/audit_recorded_telemetry.py`, over the eleven laps (10,263 in-race
frames):

| field | in-race | over whole files |
| --- | ---: | ---: |
| `gt_pos`, `gt_att`, `gt_odom` | **0.0%** | 0.0% |
| `att` (AHRS) | 100.0% | 100.0% |
| `det` / `corners` | 99.4% / 99.3% | 65.1% |
| `line` | 95.9% | 61.9% |
| `est` | 82.5% | 54.8% |
| `pnp` (metric range) | 61.0% | 42.5% |

**There is no ground truth at deploy** — not position, not attitude reference,
not odometry, in any frame of any lap. The race gives a policy its own AHRS,
its own gyro, a gate detector and a gate index. That is the entire argument for
the egocentric observation and for confining the critic's privileged terms to a
group that never leaves the simulator.

Two details worth keeping in view:

* **Availability must be measured in-race.** Pooled over whole recordings the
  corner rate reads 65%, because each file brackets the lap with a pre-race
  hold and a post-finish coast. In race it is 99.4%. The low number is the
  bracket, not the detector.
* **What actually drops is metric range**, not detection: `pnp` is present in
  61% of in-race frames, and its dropout is not random — it is the close-in
  approach, where the gate quad clips the image border. This is why the
  observation feeds normalized image corners rather than metric body-frame
  points.
* `est.v` saturates at 8.00 m/s in 10.4% of samples. It is an estimator
  artifact; the drone goes faster. A policy that trusted it would think it was
  capped at 8 m/s — and a 12 s lap needs 21.

## Warm start

The v12 run starts from the v11 run's `model_2550.pt`, re-warmed by
`scripts/rewarm_checkpoint.py`. Loading it as-is would not have worked: v11
ended at an action noise std of **0.012 / 0.035 / 0.005 / 0.308** per axis — a
policy that had stopped exploring roll, pitch and yaw almost entirely. Dropped
onto a different track it would have sampled deterministically around a
behaviour tuned for a course that no longer exists, and the run would have
looked like an instant plateau because it would have been one. The script
restores the noise, clears Adam's moment buffers, and rewinds the observation
normalizers' counts from 5.35e9 to 1e4 so the new track's statistics can move
them. The weights — 5.4 billion steps of "fly a quadrotor toward a gate" — are
what is kept.

`--std` takes **four values, one per CTBR axis**, and that is not a
convenience. The first v12 launch set all four to a flat 0.6, which restored
roll, pitch and yaw from near-zero but also doubled thrust exploration from the
0.308 it had legitimately converged to. The run then spent its first hundred
iterations killing 77% of episodes on the floor — on a course whose gates sit
at 1.36–7.05 m, where the reconstruction's sat at 2.4–30 m and the ground was
never a factor. Per-axis, the noise you want to restore is the noise the axis
lost:

    python scripts/rewarm_checkpoint.py IN.pt OUT.pt --std 0.30 0.30 0.20 0.31
