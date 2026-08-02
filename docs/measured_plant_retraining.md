# Measured-plant Isaac retraining campaign

## Evidence

Ten manual AIGP flights identify the first-order body-rate response as:

| Axis | Pole (1/s) | Time constant | Per-run IQR | DC gain | R² | p99.9 acceleration |
|---|---:|---:|---:|---:|---:|---:|
| Roll | 39.47 | 25.3 ms | 35.8--42.3 | 2.452 | 0.52 | 23.1 rad/s² |
| Pitch | 34.08 | 29.3 ms | 32.4--37.0 | 2.478 | 0.59 | 11.3 rad/s² |
| Yaw | 38.60 | 25.9 ms | 35.5--39.7 | 2.349 | 0.45 | 20.6 rad/s² |

The deployed rate-compensation reciprocals are 2.584, 2.577, and 2.252, so
steady-state command scaling agrees with the independent fit within 5.1%.
The mismatch is transient: the old training poles 122.0/119.6/42.9 are
3.09x/3.51x/1.11x faster, while its acceleration caps are
7.16x/10.14x/4.24x larger.

The fully fused takeoff provides an independent observation-contract check.
After VIO settling, the first accepted detected and map-projected gate centers
both measured approximately `(0.467, 0.852)`. The actor then emitted almost the
same saturated pitch/minimum-collective action as its nominal Isaac airborne
start. This supports a dynamics/timing diagnosis over a gate-association or
33-D layout diagnosis.

Live policy cadence averaged 40.4 Hz with long p99 stalls. The campaign treats
40 Hz as the nominal sampling period and represents stalls through randomized
action delay. Training the entire policy at the 8.5 Hz p99 tail would make a
rare scheduler event the nominal controller and is not justified.

## Fixed target contract

- Rate poles: `[39.47, 34.08, 38.60] 1/s`.
- Angular-acceleration caps: `[23.1, 11.3, 20.6] rad/s²`.
- Rotor saturation: T/W 3.6; the identified quadratic stick curve is retained.
- Actor observation and action layouts remain 33-D and 4-D.
- Seed: the proven 4x512 `checkpoints/q2_aigp_transfer_best.pt`.
- Pad-start fraction: 0.7.
- Evaluation target: measured plant at 40 Hz, four seeds 31--34, 256 attempts
  per seed, both clean and with deployment-like observation corruption.

## Five variations

| Variation | Policy rate | Delay coverage | Sensors | Plant spread | Question isolated |
|---|---:|---:|---|---|---|
| `measured_100hz` | 100 Hz | 0--10 ms | clean | fixed | Are corrected dynamics alone sufficient? |
| `measured_50hz` | 50 Hz | 0--40 ms | clean | fixed | Does moderate cadence adaptation help? |
| `measured_40hz` | 40 Hz | 0--100 ms | clean | fixed | Match the observed mean loop and tail delay |
| `fusion_40hz` | 40 Hz | 0--100 ms | corrupted | fixed | Add the deployed state-estimation/perception gap |
| `robust_fusion_40hz` | 40 Hz | 0--100 ms | corrupted | measured IQR | Add only evidence-backed plant uncertainty |

The robust pole ranges are the measured per-run IQR divided by each median:
roll 0.907--1.072, pitch 0.951--1.086, yaw 0.920--1.029. Broader historical
0.5--1.35 pole scaling is not used in this identification campaign because it
would obscure whether the measured plant fixes the transfer failure.

`dr_tau_up/down` remains an uncertainty rather than a measured quantity. In
this implementation it is a rotor-lag interpolation alpha referenced to a
2 ms physics step, not a time constant in seconds. The fixed variants retain
alpha 0.18 and the robust variant spans 0.12--0.23. Those values must not be
presented as an identified live motor time constant.

## Ten assumptions to falsify

1. The 33-D observation ordering and normalization match deployment.
2. The accepted post-takeoff gate observation is representative, not a
   one-frame coincidence.
3. The four action axes and their signs match deployment.
4. The measured rate fit is valid in the aggressive part of the envelope.
5. The p99.9 acceleration statistics reflect plant limits rather than the
   command distribution in the ten manual flights.
6. T/W 3.6 is a physical saturation limit rather than only the largest value
   excited by the data.
7. The identified quadratic collective curve remains valid near saturation.
8. A 40.4 Hz mean policy cadence can be represented by a 40 Hz synchronous
   training step plus held-action delay.
9. Long live stalls do not require recurrent state or explicit elapsed-time
   input beyond delay randomization.
10. The existing reward and 4x512 capacity remain adequate after authority is
    reduced; failure need not be fixed by adding layers.

Items 1--3 have strong current evidence from projection agreement and the
nominal-action replay, but they are not declared proven. Items 4--9 need more
telemetry or ablation evidence. Item 10 is deliberately tested with the same
network before changing capacity, keeping the plant intervention identifiable.

## Promotion rule

Every trained choice is evaluated on all four seeds under one fixed 40 Hz
measured target plant. Clean and noisy results are recorded independently.
The incumbent checkpoint is evaluated under that identical contract first.
Selection prioritizes, in order:

1. No seed-level catastrophic regression.
2. Four-seed completion fraction and mean gates.
3. Noisy completion and mean gates.
4. Lap time only among policies with comparable completion.

A single best lap or a single successful seed is not promotion evidence.

## Incumbent baseline on the measured target

Before any retraining, SHA-256
`ac5a807582c21c40b9089448564acdf03ee591ffb4dc4f72fce3b6aeef4bf35b`
was evaluated for 128 pad starts on each seed. Clean mean gates were 0, 0,
0.015625, and 0 for seeds 31--34; only two of 512 clean attempts passed gate
1 and none finished. All four noisy seeds scored zero gates across another
512 attempts. This is the required fourfold confirmation that the old 94.14%
checkpoint does not survive the combined measured-authority/40 Hz target.
Its earlier 94.14% result remains valid only for the prior Isaac plant.

The first `measured_40hz` training iteration used 2,048 environments and
reported 0.0467 gates per randomized-start episode, 0.59% track-completion
metric, and dominant floor/collision terminations. That is recorded as an
initial condition, not as evidence of improvement.

## Commands

Print every train/evaluation command without launching Isaac:

```bash
vendor/env_isaaclab5/bin/python scripts/campaign_measured_plant.py --dry-run
```

Run the initial 80-iteration, 2048-environment screen:

```bash
CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES \
  vendor/env_isaaclab5/bin/python -u scripts/campaign_measured_plant.py
```

Results are written to `outputs/measured_plant_campaign/`, and simulator logs
to `logs/runlogs/measured_plant_<variation>.log`.
