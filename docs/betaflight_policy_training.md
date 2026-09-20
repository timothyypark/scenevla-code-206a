# Costa Mesa learning through Betaflight

The active course is Richik's `aigp_costa_mesa_2lap_splits.yaml` with
`aigp_physical_qualifier_gate_ben.usda`: 24 ordered targets over two laps,
including the upper/lower opposite-direction double and two virtual timing
planes. Timing planes have no gate mesh or collision. Survey positions,
directions and opening dimensions are fixed. The earlier alternative-opening
handoff course is historical diagnostic evidence.

`drone_racer/training/train_betaflight_policy.py` trains a learning policy above
the actual, patched Betaflight 4.4.3 controller. Every accepted training
transition follows this path:

```text
39-D calibrated observation -> normalized neural policy + sampled exploration
 -> clipped roll/pitch/yaw/collective -> integer MSP RC at 50 Hz
 -> recorded-profile Betaflight -> motor output -> measured 8 kHz native plant
 -> next observation, ordered Costa Mesa crossing, collision and reward
```

This is native rigid-body simulation with the actual firmware in the learning
loop. Isaac independently checks the observation contract, gate scoring and
collision geometry. It is not yet an Isaac PhysX rollout with one firmware
instance per GPU environment, or a trained camera detector. State estimation
and gate projections remain ideal, with the measured camera calibration.
Virtual timing-plane projections are map navigation targets, not detected
physical gates. No real aircraft has been operated or qualified by these tests.

PPO collects complete episodes with one frozen actor, disarms firmware, then
updates weights. It retains every failed transport report and excludes those
traces from optimization. The 50 ms transport watchdog is unchanged. The
first experiment uses the previous 39-D nominal actor as an explicit warm
start, its fixed normalizer, a fresh critic and fresh optimizers. This prior
actor was trained on a surrogate and is not described as Betaflight-trained
until actual firmware rollout updates occur.

The declared first experiment uses four episodes per update, 16 requested
updates, 120 s episode limits, 22 V and the loaded 6/11 ms motor prior. Every
fourth reset is at the surveyed timing line; other resets cycle all 11
physical first-lap passes with independent pose/velocity jitter. Rewards are
twice distance reduction toward the current target, +10 per ordered crossing,
−0.001 per 20 ms, −20 for contact/floor/tilt/flyaway or −5 for stalling, and
−0.002 times squared raw-action excess. The current diagnostic envelope ends
episodes above 75° tilt; this restriction is not a measured airframe limit.

Policy exploration standard deviations are `[0.08, 0.08, 0.06, 0.04]` in
normalized action units. PPO uses gamma 0.9975, lambda 0.9025, clip 0.2,
up to four epochs, 256-sample minibatches, actor learning rate 3e−5 and critic
rate 3e−4, with a KL early stop at 0.015. These are declared optimizer choices,
not identified physical constants. Time-limit truncations bootstrap from the
critic; actual terminal failures and completed courses do not.

Use the CPU analysis interpreter through `uv`; it needs Torch, NumPy, SciPy,
PyYAML and the pinned numeric-plant dependency. The firmware, `bf_sitl` package
and recorded EEPROM come from the existing
[SITL reproduction guide](../patches/validation/README.md).

```bash
PYTHONPATH="$PWD:$NUMERIC_SOURCE" uv run --no-project --python "$ANALYSIS_PYTHON" \
  python drone_racer/training/train_betaflight_policy.py \
  --actor /absolute/path/to/actor_normalized.pt \
  --model docs/validation_20260920/motor_response_candidate.json \
  --source /absolute/path/to/patched-betaflight \
  --eeprom /absolute/path/to/recorded/eeprom.bin \
  --flightstack-sitl /absolute/path/to/sitl \
  --output /absolute/path/to/new-experiment \
  --port-offset 4600 --updates 16 --episodes-per-update 4 \
  --stop-utc 2026-09-20T16:45:00+00:00
```

Choose an unused local port offset and a future stop time for a new campaign.
The output contains the declared manifest, each actual rollout's command,
observation/reward/state trace and firmware log, actor exports after updates,
optimizer/critic state, progress and final status. Frozen source snapshots and
the existing dependency/firmware hashes make the overnight run reproducible.

`audit_betaflight_learning.py --runs RUN... --output NEW_REPORT.json` replays
accepted published episodes from recorded state history, reproduces exploration
noise and integer RC, and independently rescores gate crossings and rewards.
The initial frozen collectors omitted terminal root state, so their last reward
cannot be exactly rescored. The current collector saves it; a real three-second
firmware timeout trace verifies the terminal observation and reward too.

Before training, the first stochastic Costa Mesa rollout passed eight targets
before contact at 14.54 s. All 727 action intervals produced reward records,
with successful transport and disarm. A PyTest integration test then consumed
that actual trace, changed policy weights through PPO, and reproduced the
updated outputs from an independently loaded TorchScript export. An actual
Isaac test checks 300 randomly oriented body/frame overlap queries, calibrated
observations and all 24 ordered targets against the CPU adapter. These are
implementation checks, not evidence that learning has improved race completion.

A parallel declared arm uses `--domain-randomization --timing-role train`.
Its per-episode ranges are mass 1.625–1.71 kg, voltage 22–25 V, thrust
coefficient 7.5–7.7e−6, reaction-torque coefficient 0.012–0.015 m, loaded motor
lag 5–8 ms up / 10–16 ms down, horizontal drag 0.30–0.33 /s and roll torque
scale 0.4–0.6. Inertia stays at the measured bench prior, pitch scale stays at
unmeasured 1 and vertical drag at unknown 0. These ranges mix measurements
and declared prior uncertainty; they are not posterior confidence intervals.
It also replays paired camera/IMU ages from training-role MCAPs. This bundled
robustness comparison cannot identify plant versus timing effects separately.
Both arms use the same warm start, optimizer and reset/noise seed sequence.
The randomized collector also logs the sampled physical parameters explicitly.

The prospective comparison declared at 15:11 UTC freezes update **8** from
both arms and compares them with the common warm start on nine fresh paired
cases: four handoffs, upper/lower double-gate starts, one randomized-plant
handoff and two held-out sensor-timing roles. Its
[recorded plan](validation_20260920/betaflight_evaluation_08_plan.json) fixes
seeds, 120 s limits and a 16:45 UTC launch deadline before either checkpoint
exists. `drone_racer/training/evaluate_betaflight_training.py` waits for both
checkpoints, verifies hashes, copies actors, runs all 27 trials and retains
failures without retries. This is a small diagnostic conditional on these
training runs, not a broad success-rate estimate or best-checkpoint search.
Training continues toward the separately declared 16 updates.

Professional-pilot blackboxes supply dynamics
evidence; MCAP supplies image and sensor-timing evidence. Their unsynchronized
DVR video and missing translational ground truth do not supply complete
39-D imitation labels. See the campaign log for actual training outcomes and
remaining transfer limitations.
