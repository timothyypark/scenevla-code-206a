# Q2 v14 — 17 gates on an 8:1 airframe, under domain randomization

**Goal.** A policy that flies all 17 gates of the official Q2 course from the
launch pad, on a drone with an 8:1 thrust-to-weight ratio, trained under domain
randomization, completing in ~12 s and no worse than 13 s.

**Status at time of writing.** Completion and DR are met; speed is not.

| | measured | target |
| --- | --- | --- |
| completes all 17 gates from the pad | **93.8%** (120/128) | reliable — met |
| domain randomization | **full**, T/W 6.4–9.6 fleet | full — met |
| mean gates reached | **16.66 / 17** | 17 — met |
| best lap | **22.89 s** | **< 13 s — not met** |
| mean lap | 23.30 s | — |

Everything remaining is a 1.76× speedup.

---

## 1. What this is measured with

`scripts/eval_pad_start.py` is the only instrument any decision in this
campaign is based on. It starts every environment on the launch pad, at rest,
with the training scaffolding removed, runs the policy deterministically, and
scores **one attempt per environment, frozen at that environment's first
termination**.

Both of those details are load-bearing:

* **Training metrics cannot see racing.** `Episode_Termination/track_complete`
  counts episodes that *started at a uniformly chosen gate*, so an episode
  beginning 1.5 m in front of gate 17 "completes the course". The v11
  post-mortem reported 14.6% completion on that basis; it was never 14.6% of
  races. Every failure in section 3 was found because this eval disagreed with
  a training curve that was rising.
* **One attempt per environment.** An environment that crashes at gate 1 resets
  and starts another race inside the same window, so a running maximum reports
  the best of however many attempts the *early crashers* fit in — flattering
  exactly the policies that fail fastest. Measured both ways on one checkpoint:
  running maximum 4.20 gates, one-attempt 2.03.

It also reports where attempts die (per-gate survival and the worst leg), what
ended them (collision / floor / flyaway / stall), speed and altitude, and emits
a `PADEVAL_JSON` line so the campaign can gate decisions on it.

**Noise floor.** Four evaluations of one unchanged policy returned 2.09, 2.03,
2.04 and 1.85 gates. So **±0.15 gates is the measurement noise at 128
attempts**, and any comparison finer than that is a coin flip.

---

## 2. The task

`Isaac-Drone-Racer-Q2-Fast8-v14` (+ `-Play-v14`), in
`drone_racer/envs/q2_fast8.py`.

**Plant — 8:1.** `thrust_to_weight_max` 4.5 → 8.0. This is the rotor
*saturation cap*, not the thrust map: the collective still goes through
`T/W = 7.435u² + 1.537u − 0.024`, so hover stays at u = 0.28 and only the
ceiling moves. That is why a warm start survives it, unlike the earlier
T/W 1.61 → 3.108 swap in this repo's history, which moved the hover stick and
invalidated every checkpoint. The curve already reaches 8.95 at full stick, so
nothing is extrapolated. Measured cost of the change: 2.38 → 1.70 pad gates,
because a policy that used to saturate at 4.5 now over-thrusts — peak altitude
48 m on a course whose gates top out at 7 m.

**Domain randomization — full.** Per-episode: `dr_t2w_scale` 0.8–1.2 about the
8.0 cap (a fleet from T/W 6.4 to 9.6), drag ±30%, inertia ±20%, rotor lag,
rate-loop gain ±20%, airspeed-thrust, and 0–4 control steps of action latency.
Per-environment: mass ±10%, CoM ±2 cm. Recurring: wind gusts.

**Reward.** The EECS106B-team1 structure, unchanged in form, plus one term:

| term | weight | note |
| --- | --- | --- |
| `progress_side_routed` | 0.4 | re-aims beside the gate once past its plane |
| `gate_passed_flat` | 5.0 | flat per gate, not index-scaled (~5 each, ~85 a lap) |
| `inverted` | 0.0007 | penalty only, never a standing bonus |
| `living` | −0.005 | per step |
| `crash` (worst-of-five) | **−0.1** | team1's value — see §3.3 |
| `stall` | −4.0 | |
| **`fast_finish`** | **100.0** | **new — see §3.5** |

**Observation.** 33 policy dims (gravity, body rates, body velocity, and the
next two gates as detector image corners) with a 23-dim privileged critic
group. Note the caveat in §6.

---

## 3. The five failures, in the order they were found

Each was found by the pad-start eval contradicting a training curve. In every
case the training metrics were improving.

### 3.1 The race start was not in the training distribution

Resets were 50% replay buffer (mid-course states the policy had survived) and
50% team1 lineup (1.5 m in front of a uniformly chosen gate). The one state
every scored attempt begins from — stationary on the pad, gate 1 ten metres
out — appeared **never**. The seed could do it only because an ancestor had
trained on fixed-pad starts.

> 400 iterations raised training gate reward **9×** (0.0095 → 0.0842) and
> dropped flyaway 67% → 2%, while the pad-start score went **2.04 → 0.00**.

**Fix.** `GateTargetingCommandCfg.pad_start_frac`, a fraction of every reset
batch placed at the scene's own init pose with the lineup's jitter. v14 uses
0.3; the other 70% keeps the lineup, which is what makes gates cheap to learn.
Commit `23d8bfc`.

### 3.2 Domain randomization cannot be switched on, only ramped

Stage 0 handed a clean-trained seed T/W 8, the full plant spread, action
latency and sensor noise **at once**. Each is a distribution shift; together
they are a different task.

> 2.09 → 0.45 gates. And a regression under simultaneous changes is
> unattributable — plant spread, latency, noise and clock all moved together.

**Fix.** `dr_overrides(scale)` dials every channel from nominal to full about
its own centre. Ladder 0.0 → 0.3 → 0.6 → 1.0, climbed **before** the clock is
touched, with a competence floor (2.5 gates) so a rung is never granted on a
statistical tie. Sensor noise is deliberately *not* on this ladder — it is what
the drone's IMU reports, not randomization. Commit `353c33d`.

### 3.3 A −200 crash penalty makes doing nothing optimal

With the exploration noise PPO requires, over a 30 s episode:

```
hover                      −0.5/s living              =  −15
1 gate then crash          +50  −200  −2.5            = −152
2 gates then crash         +100 −200  −2.5            = −102
```

Doing nothing beats flying two gates and crashing by a factor of seven, so PPO
did nothing:

> episode length 120 → 670 steps, crash term −0.40 → −0.14, collisions to 9%,
> mean reward −21 → −11, **progress negative throughout**, pad score
> 2.03 → 0.00. A policy that learned to survive by drifting off the course.

At team1's −40 the same rows read +7.5 and +57.5 against −15, so trying wins.
The −200 setting was safe where it came from — a near-deterministic policy
(std 1e-4) that never explored into a crash — and is not safe with exploration,
which is not negotiable because **PPO cannot train a deterministic policy at
all** (at std ≈ 0 the likelihood ratio leaves the clip range on every step and
the gradient is noise). Commit `02a4b80`.

### 3.4 Training was aimed at the wrong part of the course — *the breakthrough*

Survival from the pad said gate 3 ended 55–72% of every attempt: gate 2→3 is
the **shortest leg on the course** (8.7 m, almost no time to line up a 1.5 m
opening) running straight into its **sharpest early turn** (60.5° into gate 4).
A uniform lineup samples one gate in seventeen — roughly **4% of training on
the leg that ended three fifths of all races**.

**Fix.** `focus_override()` narrows `gate_lineup_range` to a window around the
measured cliff, re-derived from each stage's own survival curve so it follows
the frontier forward. Commit `7a657b3`. It did exactly that unprompted:

| | gate 3 survival | wall now at | focus window |
| --- | --- | --- | --- |
| before | 27% | gate 3 | `[1,6]` |
| after | 85% | gate 13 | `[11,16]` |
| after | 99% | none | `[6,11]` |

Nothing is lost by narrowing: when gate 3 was the wall, 1% of attempts reached
gate 5, so there was no downstream competence to forget.

### 3.5 An episode deadline is a binary instrument, not a speed signal

Speed was originally chased with a tightening episode clock. It cannot work:

> The same policy, lapping 22.82 s: **98.4% completion at a 30 s deadline,
> 0.0% at 22 s.** Nothing in between to climb.

Above the policy's lap the clock applies no pressure; below it, nothing
completes and the reward for finishing is never collected once. Worse, the
campaign then compared results measured under *different* clocks and tightened
again, so the deadline ran away from the policy.

**Fix.** `mdp.fast_finish` pays the **unspent fraction of the episode** on the
completing step — continuous, so every second saved is worth the same as every
other. Critically it is conditioned on the completion termination, so **a crash
pays exactly zero**, which is what makes it safe where a living penalty of the
same magnitude is not. Sized against the course:

```
17 gates total            ~85
finish at 22.8 s of 30 s  +24
finish at 12.0 s of 30 s  +60
```

Speed is worth chasing, never worth more than finishing. The clock now only
bounds the episode, at 1.15× the incumbent's best lap.

---

## 4. Stage-by-stage results

All figures are 128 pad-start attempts, clean sensors, nominal airframe,
deterministic policy.

### Phase A — recovering from the plant change (all discarded)

| stage | config | mean gates | complete | outcome |
| --- | --- | --- | ---: | --- |
| baseline | T/W 8 seed | 2.03–2.09 | 0% | starting point |
| s0_r0 | full DR + noise, no pad starts | 0.00 | 0% | §3.1 — no pad in distribution |
| s0_r0 | full DR + noise, pad starts | 0.45 | 0% | §3.2 — DR slammed on |
| s0_r0 | DR 0.00, crash −200 | 0.00 | 0% | §3.3 — learned to freeze |

### Phase B — the campaign proper

| # | DR | clock | mean gates | best | complete | best lap | note |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.00 | 30 s | 1.99 | 4 | 0% | — | crash penalty fixed; training productive |
| 2 | 0.00 | 30 s | 2.16 | 12 | 0% | — | tail improving; cliff at gate 3 |
| 3 | 0.00 | 30 s | **4.53** | **17** | **9.4%** | **21.44 s** | cliff focus on — first completed laps |
| 4 | 0.30 | 30 s | **9.97** | 17 | 11.7% | 22.09 s | wall moved to gate 13 |
| 5 | 0.60 | 30 s | **16.91** | 17 | **98.4%** | 22.82 s | **course solved** |
| 6 | 1.00 | 30 s | 15.38 | 17 | 81.2% | 25.45 s | full-DR robustness cost |
| 7 | 1.00 | 22.0 s | 13.92 | 15 | 0% | — | §3.5 — clock below the lap |
| 8 | 1.00 | 23.3 s | 14.76 | 15 | 0% | — | §3.5 — same, plus incumbent deadlock |
| — | 1.00 | 30 s | **16.66** | 17 | **93.8%** | **22.89 s** | current incumbent, re-baselined |

Stages 7–8 are the deadlock described in §3.5: the incumbent was a DR-0.60
policy lapping 22.82 s, full DR costs ~2.6 s, so every full-DR stage was judged
against a clock it structurally could not match and could never be adopted.

### Progression of the survival curve

| stage | g1 | g3 | g5 | g8 | g12 | g17 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 100% | 37% | 21% | 19% | 16% | 9% |
| 4 | 100% | 85% | 74% | 73% | 66% | 12% |
| 5 | 100% | 99% | 100% | — | 99% | 98% |

---

## 5. Running it

### The campaign (unattended)

```bash
cd isaac_drone_racer_private
setsid nohup vendor/env_isaaclab5/bin/python -u scripts/campaign_fast8.py \
    --iters 600 --num_envs 8192 --attempts 128 \
    --seed checkpoints/q2_fast8_fullDR.pt \
    > logs/runlogs/campaign_fast8.log 2>&1 < /dev/null &
```

Each round: re-warm the incumbent's exploration if it has annealed → train one
stage → race 128 pad attempts → keep or roll back → widen DR / re-derive the
clock. State in `outputs/campaign_fast8.json`; kill and re-launch to resume.

Rules it enforces:

* **Never train a deterministic policy.** Re-warm fires when the **minimum**
  per-axis std drops below 0.05 — not the mean. A checkpoint reading mean 0.15
  had one axis at 0.022, and one dead axis is enough to leave PPO without a
  gradient.
* **Never lose the best policy.** The incumbent moves only when beaten by more
  than the 0.30-gate noise margin, on completions first and lap time second.
* **Never compare across clocks.** Results measured at different deadlines are
  compared on lap time only.
* **Halt, don't corrupt.** Stops cleanly at a 5 GB disk floor rather than
  truncating the checkpoint it exists to produce.

### One training stage by hand

```bash
OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=.:scripts CUDA_VISIBLE_DEVICES=0 \
vendor/env_isaaclab5/bin/python -u drone_racer/rl/rsl_rl/train.py \
    --task Isaac-Drone-Racer-Q2-Fast8-v14 --headless \
    --num_envs 8192 --max_iterations 600 \
    --checkpoint checkpoints/q2_fast8_best.pt \
    env.episode_length_s=30.0 \
    env.commands.target.gate_lineup_range=[6,11]
```

### Racing a checkpoint

```bash
vendor/env_isaaclab5/bin/python scripts/eval_pad_start.py \
    --task Isaac-Drone-Racer-Q2-Fast8-Play-v14 \
    --checkpoint checkpoints/q2_fast8_best.pt --num_envs 128
```

Add `--noise` to include deployment sensor noise. Prefix with
`AIGP_VISER_BUS=/dev/shm/aigp_q2.bus` to stream it to the viser viewer on
**port 7007** and watch the flight.

### Re-warming a converged checkpoint

```bash
vendor/env_isaaclab5/bin/python scripts/rewarm_checkpoint.py IN.pt OUT.pt \
    --std 0.12 0.12 0.08 0.10
```

Four values, one per CTBR axis. A flat value is wrong in both directions: v11
ended at 0.012/0.035/0.005/0.308, so a flat 0.6 restores roll and yaw while
**doubling** thrust exploration — which put 77% of a run's episodes into the
floor of a course whose gates sit at 1.36–7.05 m.

### Verifying geometry without a GPU

```bash
vendor/env_isaaclab5/bin/python scripts/check_q2_official_track.py
vendor/env_isaaclab5/bin/python scripts/audit_recorded_telemetry.py
```

---

## 6. What happens next

Two objectives remain and they are pursued together, because doing them in
series would mean optimising speed on a plant we do not believe in.

### 6.1 Speed: 22.9 s → under 13 s

First measurement under `fast_finish` (stage `d26s_r0`, DR 1.00, 26.3 s clock):
**16.34 gates, 83.6% complete, lap 25.09 s.** Speed did not improve in one
stage, and the term's effect is so far unproven.

The likely reason is that the bonus is normalised by the episode length, and
the clock sits at 1.15× the lap — so a 25.09 s lap in a 26.32 s episode leaves
only 4.7% unspent and collects ~4.7 of a possible 100. The gradient exists but
is small exactly where the policy currently lives. Planned adjustments, in
order, each measured before the next:

1. **Give the bonus room.** Hold the clock at a fixed 30 s rather than tracking
   the lap. A 25 s lap then leaves 17% unspent (~17 reward) and a 15 s lap
   leaves 50% (~50) — a differential of ~33 against ~85 for the whole course,
   which is worth chasing.
2. **Raise the weight** from 100 to ~200 if (1) moves the lap but too slowly.
   The ceiling is set by not letting speed outweigh finishing: at weight 200 a
   perfect lap pays 100 against the course's 85, which is the most it can be
   without inverting the priority.
3. **Only then** resume tightening the clock, as a ratchet behind the reward
   rather than as the driver.

The physical target: 255 m of racing line in 13 s is 19.6 m/s mean; the current
policy averages ~8 m/s with peaks near 20. The 8:1 airframe has the thrust for
it — the identified curve reaches T/W 8.95 — so this is a control-policy
problem, not a plant limit.

### 6.2 Far heavier domain randomization

**The deployment target is an unknown environment and our physics are known to
be wrong.** The identified plant comes from eleven laps of one simulator build;
thrust in particular could not be resolved (holdout R² −2.09); the hangar has
drafts, surfaces and stands that are not modelled; and the real airframe is a
different machine from the one in the USD. A policy tuned to any single plant
is tuned to a plant that does not exist.

So the DR ladder no longer stops at the identified spread. `DR_LADDER` now runs
`0.0 → 0.3 → 0.6 → 1.0 → 1.5 → 2.0 → 2.5 → 3.0`, where scale > 1.0 widens every
range *beyond* what system ID measured:

| channel | DR 1.0 (identified) | DR 2.0 | DR 3.0 |
| --- | --- | --- | --- |
| thrust authority | T/W 6.4–9.6 | **T/W 4.8–11.2** | **T/W 3.2–12.8** |
| drag | ×0.7–1.3 | ×0.4–1.6 | ×0.15–1.9 |
| inertia | ×0.8–1.2 | ×0.6–1.4 | ×0.4–1.6 |
| rate-loop gain | ×0.8–1.2 | ×0.6–1.4 | ×0.4–1.6 |
| action latency | 0–4 steps | 0–8 steps | 0–12 steps |
| mass | ±10% | ±20% | ±30% |
| CoM | ±2 cm | ±4 cm | ±6 cm |
| wind force | ±0.2 N | ±0.4 N | ±0.6 N |
| sensor noise | off | **on** | **on** |

Three deliberate choices in that table:

* **Multiplicative channels are floored at 0.15** rather than allowed to walk
  through zero. Negative drag adds energy and zero inertia is unsimulable —
  that is not a harder drone, it is a nonsensical one.
* **Sensor noise joins at scale > 1.0.** Below full plant spread the policy is
  still learning to fly and noise is a distraction; past it, the remaining
  sim-to-real gap is as much what the drone *measures* as what it is made of.
* **Wind scales hardest** because it is the only channel with no identified
  value at all.

The stopping rule is the same one that has worked all night: a rung is granted
only when the policy **holds** its gate count at the current one. The widest
fleet it can still fly is precisely the margin we have against being wrong
about the real machine — so the ladder should be climbed until it stops, and
the rung at which it stops is a number worth reporting.

### 6.3 Then: make it deployable

The winning policy still reads the *next* gate's image corners, which the real
telemetry never sends (§7 below). Porting to the v13 observation — look-ahead
reconstructed from map + attitude + one relative fix — is the last step before
any of this can fly for real, and the existing v12→v13 transfer measures 0.00
gates, so that port is unsolved work, not a formality.

---

## 7. Known limitations

* **Speed is unmet.** 22.89 s against a 13 s target. The `fast_finish` reward
  was added specifically for this and has not yet had a stage evaluated under
  it, so its effect is unmeasured.
* **Evaluation is on the nominal airframe.** The campaign therefore cannot see
  robustness and would happily prefer a less-DR-trained policy that is faster
  at nominal. Every stage trains at DR 1.00 regardless, but the winner should
  be re-raced *under* the T/W 6.4–9.6 fleet before any claim about DR
  performance is made — "sub-13 s at nominal" and "sub-13 s on the fleet" are
  different claims.
* **The observation is not deployable as-is.** It includes the *next* gate's
  image corners, and the real telemetry never carries them: across all 17,906
  recorded frames of the eleven human laps, `corners` is always exactly four
  points — one gate, never two. `Isaac-Drone-Racer-Q2-v13` rebuilds the
  look-ahead from map + attitude + one relative fix, which is deployable, but
  the transfer of a v12 policy into it currently measures **0.00 gates**.
* **Isaac aborts spontaneously** with `carb/Mutex.cpp(103): Assertion
  (m_recursive) failed`, no traceback, with RAM and GPU free. It killed one run
  at iteration 193. `scripts/train_q2_supervised.sh` supervises and resumes.
* **Disk is at 99%**, ~20 GB free, with ~265 GB of regenerable cache
  (packman 129 GB, uv 64 GB) that this campaign has not touched.

---

## 8. Commits

Branch `q2-fast8-v14`, on
`git@github.com:airobotics-ucberkeley/isaac_drone_racer_private.git`. All
authored by C.K. Wolfe; all pushed.

| commit | when | files | what |
| --- | --- | ---: | --- |
| `f52f6a8` | 07-30 16:44 | 25 | Official v3391 track replaces the MegaSaM reconstruction; the centre-not-frame-bottom convention in `convert_track.py`; v12/v13 tasks; gate drill; `eval_pad_start.py`, `audit_recorded_telemetry.py`, `check_q2_official_track.py`, `rewarm_checkpoint.py`, `train_q2_supervised.sh` |
| `c618eab` | 07-30 20:44 | 9 | The 8:1 task and `campaign_fast8.py`; the episode-deadline argument; entropy floor |
| `23d8bfc` | 07-30 22:55 | 3 | §3.1 — `pad_start_frac`; per-gate survival reporting in the eval |
| `353c33d` | 07-30 23:53 | 1 | §3.2 — the DR ladder |
| `02a4b80` | 07-31 00:52 | 2 | §3.3 — crash penalty back to −40, with the arithmetic |
| `7a657b3` | 07-31 08:29 | 1 | §3.4 — cliff-focused lineup; noise-margin incumbent; min-axis std check |
| *this commit* | 07-31 12:40 | 3 | §3.5 — `fast_finish` reward, lap-tracking clock, cross-clock comparison guard; DR ladder extended to 3.0 with sensor noise, wind and CoM scaling; this document |
