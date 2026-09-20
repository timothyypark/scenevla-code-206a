# Physical Archer B2 training candidate

> **2026-09-20 14:39 UTC direction supersedes earlier recommendations:** use
> Richik's Costa Mesa split-S two-lap track and Ben's physical gate asset.
> Train the learning policy with its commands passing through actual Betaflight.
> Earlier handoff-map and surrogate-controller results below are historical
> diagnostic evidence, not the current target or a zero-shot transfer claim.


This is a separate physical-airframe experiment. It does not reuse the
competition simulator's plant, detector statistics, camera, or 33-D policies.
Passing software integration checks does not establish zero-shot flight transfer.
The [campaign log](overnight_validation_20260920.md) records current outcomes.

## Evidence and explicit assumptions

| Component | Candidate and evidence | Remaining uncertainty |
| --- | --- | --- |
| Body | Bench mass 1.625 kg; principal inertia `[0.00829, 0.00966, 0.01793]` kg m² | No mass/inertia distribution is inferred from the small source set |
| Collision envelope | 219 × 283 mm motor rectangle plus 203 mm swept prop diameter: 422 × 486 mm | The 200 mm vertical envelope is an unmeasured clearance assumption; this box is not an appearance model |
| Motor map | Frozen whole-flight-separated command/voltage-to-RPM fit, canonical FL/FR/RR/RL order | The trained upper command 0.52876 bounds rotor-force allocation; full-throttle extrapolation is excluded |
| Collective response | Loaded prior 6/11 ms or observed RPM candidate 24.49/36.90 ms | RPM observation filtering is unresolved; filtered accelerometer validation does not significantly distinguish these physical-lag hypotheses |
| Rotation | Frozen internal-setpoint-to-filtered-gyro model; pooled tau 4/3/12 ms, delay 8/8/2 ms | Effective dynamics include observation filtering; this is not an identified physical torque law |
| RC | Reconstructed recorded profile, integer throttle lookup, 15 Hz rate PT3, 10 Hz collective PT3, throttle boost 5 with 15 Hz PT1, thrust linearization 40 | Boost is in the historical blackbox headers; thrust linearization comes from the current export because the historical headers omit it. Custom hardware firmware and DShot/RPM filtering are not reproduced by upstream SITL |
| Camera | Paired Kalibr pinhole/radtan solve, full `T_cam_imu`, translation and 22.35° optical-axis uptilt | IMU axes/origin are provisionally aligned with the simulated body/COM frame |
| Sensors | Contiguous, paired recorder-age sequences from two training flights | Recorder arrival is not detector, AHRS or VIO completion time; their error distributions remain unmeasured |
| Estimation | Ideal attitude/rate at IMU age; ideal velocity and projected corners at camera age | Camera-driven velocity timing is a hypothesis. Gate association is ideal; frustum visibility omits occlusion and detector failures |
| Course | Primary handoff: 10 stations, 11 physical openings, either stacked opening, two laps then timing line | Terrain and objects absent from the supplied physical geometry are not invented |

The rotation surrogate receives the RC-smoothed setpoint. It does **not** add
the motor lag beneath the identified rate loop. Collective rotor speed has its
own lag. Requested moments are projected through the rectangular rotor
allocation. A common scale on the differential rotor forces enforces nonnegative
forces and the static fit's upper command envelope while preserving collective.
Collective itself is bounded by the weakest rotor's equal-force capacity.
Independent clipping previously created excess collective under rotation noise;
the original model remains frozen as an explicit training control.

This feasibility projection is a conservative model assumption, not Betaflight's
mixer implementation. Paired actual-firmware noise trials show that preserving
collective reduces the large original lift error but omits some real mixer/motor
coupling. Neither projection identifies transient rotor-inertia torque. Software
training comparisons and actual SITL evaluation must retain this uncertainty.
The [paired noise comparison](validation_20260920/collective_noise_comparison.svg)
shows both the high-noise improvement and the low-noise/yaw counterexamples.

Nominal voltage is 22 V, thrust coefficient 7.611e-6, horizontal body drag
0.315/s, vertical drag zero. The latter is unmeasured. Roll moment uses the
source prior's 0.5 effectiveness factor; pitch 1.0 and reaction arm 0.015 m
are retained priors. PhysX integrates gravity and gyroscopic forces with the
measured mass/inertia and without hidden linear or angular damping.

The frozen native SITL baseline likewise omits explicit yaw damping. Source
evidence E31 reports a0.38/s yaw-damping coefficient jointly with reaction arm
0.015m and rotor inertia2.4e-5kgm². A separately declared native diagnostic
compares zero and0.38/s while keeping those other parameters fixed. This is a
physical-prior sensitivity check; adding that damping underneath the already
identified closed-loop training response would double-count part of its
effective behavior. Its baseline and prior results must remain distinguishable.

A [fixed-prior angular-momentum audit](validation_20260920/torque_prior_validation.json)
uses recorded motor speeds directly, bypassing the static motor map and actuator
lag. Across four flights, untrimmed 0.3-second rate-change RMSE is 1.36–4.48 rad/s
in roll and 4.21–8.68 rad/s in pitch. The yaw-damping prior improves three
flights but worsens the validation orbit (0.229 to 0.278 rad/s). Halving the
integration interval changes predictions by at most 0.031 rad/s RMS; decoded
units and motor ordering were checked against the official CSV and source E13.
The [residual plots](validation_20260920/torque_prior_validation.svg) retain all
powered windows, with no error-based selection or fitted trim subtraction.

This rejects the untrimmed torque model as a complete description of these
recordings. It does not individually invalidate the bench inertias or isolate a
unique aerodynamic mechanism. Source E32 explicitly requires removal of unequal
hover trim, uses per-maneuver bias, reports maneuver-dependent roll effectiveness,
and leaves pitch effectiveness unmeasured. The native baseline does not reproduce
those trim/aerodynamic effects. Gyro/RPM filtering and timing can also contribute
to residuals. The source already discusses these flights, so this is not wholly
unseen hardware validation. The effective closed-loop training fit remains a
separate model; none of its parameters was changed to absorb these errors.

The randomized task draws whole per-flight rate models jointly, rather than
independently scrambling axis poles/gains/delays. It draws one of the two motor
hypotheses, voltage uniformly in 22–25 V, thrust coefficient in 7.5–7.7e-6,
and horizontal drag in 0.30–0.33/s. These bounded priors are not confidence
intervals. Additional transport delay spans 0–20 ms in 2 ms steps, an explicit
one-policy-period design uncertainty outside the internal-setpoint fit.

The [voltage coverage audit](validation_20260920/voltage_support.json) measures
the limits of that fixed range. Of powered samples below the 50 m/s² impact
screen, 0.061% and 0.063% fall outside 22–25 V in the two training flights,
1.94% in the validation orbit, and 9.70% in the reserved steps. Applying the
original static-fit quality gate gives 0.023%, 0.0045%, 1.36% and 3.02%,
respectively. These are sample fractions, not independent confidence intervals.
Source E28 also reports separate bag hover at 20.8 V and a 7% lower thrust/mass
ratio with battery mass unresolved. This DR experiment therefore does not cover
the full recorded battery/airframe envelope. Its frozen bounds are retained for
the declared comparison; low-voltage sensitivity is evaluated separately.

Sensor replay draws a contiguous window long enough for the whole episode
from one training flight. The stressed and reserved flights remain separate.
The 500 Hz root-state buffer samples causally by rounding each recorded age
backward; discretization adds less than 2 ms. The actor receives the age that
was actually used. Reset fills that environment's history with its new handoff
state; it does not leak the preceding episode into the next.

## Actor and command contract

The actor takes 39 values in this order:

1. Body gravity unit vector (3).
2. Body gyro in rad/s (3).
3. Body velocity in m/s (3).
4. Current then next gate's four inner corners, each `[u,v,visible]` (24).
   Distorted pixels use `u=2*x/1920-1`, `v=2*y/1080-1`; invisible corners are
   `[0,0,0]`. This includes camera translation and the full calibrated rotation.
5. Camera and IMU ages in seconds (2).
6. Previous clipped policy action (4).

Network normalization is learned by RSL-RL and must accompany any export.
The critic additionally receives 20 simulator geometry/velocity values.

Actions are normalized `[roll,pitch,yaw,collective]`, clipped to `[-1,1]`.
Their candidate bounds are `[2,1,2]` rad/s and throttle RC 1100–1400. They
are deliberately bounded training choices, not measured maximum aircraft
authority. The shared converter produces integer AETR MSP channels, reverses
yaw for that boundary, and decodes the actual quantized sticks before filtering.
The policy runs at 50 Hz, physics at 500 Hz; the RC PT3 update equals eight
updates at the recorded 250 µs PID period.
Collective uses the coupled PT3/boost filter's exact eight-update transition,
then the firmware's thrust compensation and linearization functions. A compiled
upstream C transient test checks all of these stages together. The correction
changes nominal static-hover initialization from RC1206 to RC1195; the earlier
training screens retain their original model and are not relabeled. Analog
SITL output truncates to integer PWM, while the surrogate retains continuous
motor fractions; their residual steady-thrust difference remains explicit.

## Tasks and reproduction

- `Isaac-Archer-B2-Physical-Train-v1`: clean nominal model; randomized gate
  approaches, with 25% airborne starts at the actual course handoff.
- `Isaac-Archer-B2-Physical-DR-v1`: the same starts with the declared plant
  hypotheses and training-only paired timing replay.
- `Isaac-Archer-B2-Physical-Eval-v1`: nominal, fixed course handoff, two-lap
  scoring. This is an airborne handoff; takeoff is outside this experiment.

The training/approach mixture perturbs gate approaches but leaves its 25%
handoff component at one fixed pose and zero velocity. Vectorized scene origins
introduce small floating-point differences between those copies. Their outcomes
do not measure robustness to handoff errors. The separately declared held-out
`--start handoff` evaluation perturbs position, attitude and linear velocity;
screen summaries report repeated initial states explicitly. These distributions
remain frozen during the campaign rather than changing after seeing scores.

All use separate 3×512 actor/critic PPO networks. The 100 Hz baseline discount
and GAE factors are squared at 50 Hz to retain their time horizons. Rewards
and reset ranges are declared design choices and need outcome-based evaluation.

```bash
OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD" \
uv run --no-project --python /path/to/isaac/python python -u \
  drone_racer/training/rsl_rl/train.py \
  --task Isaac-Archer-B2-Physical-Train-v1 --headless \
  --num_envs 512 --max_iterations 10 --seed 20260920 --logger tensorboard

OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD" \
uv run --no-project --python /path/to/isaac/python \
  scripts/validation/isaac_pytest.py -q tests/isaac/test_physical_training_integration.py

AIGP_PHYSICAL_DR=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$PWD" \
uv run --no-project --python /path/to/isaac/python \
  scripts/validation/isaac_pytest.py -q tests/isaac/test_physical_training_integration.py
```

The campaign uses Isaac Sim 5.1, IsaacLab 2.3.1, Torch 2.7, NumPy 1.26.4 and
the repository-pinned `rsl-rl-lib==3.0.1`. Its initial trainer environment lacked
RSL-RL; installing that pinned dependency preserved the Isaac NumPy requirement.

## Integration evidence

Actual GPU tests verify USD mass/inertia, all three collision extents, free
fall, applied torque, settled ground-support impulse, nominal and randomized
hover, each rate-axis response, 39-D observations, and partial environment
resets. GPU state writes leave CPU scene-query dynamic transforms stale in
this runtime: shape queries therefore run at initialization, and moving-body
contact is independently checked through physical ground support.

Compiled upstream C checks cover the integer throttle table, repeated PT3
updates, and the collective PT1 boost and thrust-linearization trajectory.
Seven actual SITL steady outputs agree within one PWM unit; see
[the collective boundary report](validation_20260920/collective_boundary.json).
Independent OpenCV projection agrees with the shared camera model;
actual stressed timing samples verify causal history selection within one
physics tick. The Isaac pytest wrapper preserves the test result through Kit's
fast shutdown; a failed test cannot be reported solely from a zero process exit.

Training and full-course success are tracked separately from these checks.
`drone_racer/validation/evaluate_physical_policy.py` records one complete first
episode per environment, retains active masks in diagnostic traces, checks
input hashes before/after evaluation, and exports the actor with normalization.
Its export is compared against the runner's inference throughout evaluation.
The hardware/SITL response discrepancy, detector/estimator errors, and actual
physical transfer remain qualification items even when the software checks pass.

Gate identity timing also matters: Isaac updates the gate index on a crossing
but publishes the pre-increment current/lookahead corner pair for that policy
frame. The CPU SITL runner captures corners before advancing the course so it
matches that20ms observation transition. An actual Isaac integration test checks
both the crossing frame and following frame across20 passages, including both
stacked openings. Event termination/contact differences between the two engines
remain separate from actor-input parity.
