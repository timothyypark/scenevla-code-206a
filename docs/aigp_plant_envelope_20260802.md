# AIGP plant envelope for PPO retraining

## Deep stable-policy continuation

The AIGP runner uses a `6x512` ReLU actor and critic. Two identity layers are
inserted into the stable `4x512` checkpoint with
`scripts/expand_policy_depth.py`; this preserves actor and critic outputs
exactly while giving PPO additional trainable depth. The optimizer is reset
because its parameter groups do not describe the expanded network.

The measured-domain randomization is deliberately narrow: rate gains vary by
`0.90-1.08`, `0.90-1.10`, and `0.90-1.05`; per-channel latency varies by one
100 Hz step around `3/3/2/3`; thrust authority varies by `0.92-1.08`; drag by
`0.85-1.15`; inertia by `0.90-1.10`; and rotor response by `0.12-0.23`. Sensor
corruption remains enabled because it is part of the deployed observation
process. These ranges bracket the identified plant without treating the
contact-contaminated high-command trials as valid dynamics measurements.

Before training, the expanded seed produced bit-identical outputs on 1,024
random actor and critic inputs and passed 16 deterministic pad launches with
zero floor, collision, flyaway, or action-bound terminations. Training starts
with action noise `0.05`, 4,096 environments, and 25% pad starts. A checkpoint
is a deployment candidate only after a fresh pad-start evaluation; randomized
training gate metrics are not a full-lap score.

### Live simulator time variation

The deployed AIGP simulator injects random dynamics variation while an episode
is running. That is distinct from Isaac's current CTBR domain randomization,
which samples plant parameters only at reset. The current run does contain
online observation noise, including temporally correlated gate-pose error, but
its rate gain, latency, thrust, drag, inertia, and rotor-response samples remain
fixed within an episode. Treat this run as the static-plant DR baseline. Before
selecting a transfer checkpoint, add a second stage with bounded,
temporally-correlated online modulation and compare it against this baseline;
do not emulate the live simulator with independent white parameter jumps.

### Rejected run: `human_envelope_6x512_dr_v4`

Stopped at iteration 343 after 180.4 million steps. The deeper network itself
was not the failure: its seed was exactly function-preserving and passed all 16
deterministic launch checks. PPO did not discover forward racing from the
compressed hover-biased seed. At termination, mean randomized-start gate count
was 0.038, with 70.2% stalled, 18.3% flyaway, 8.4% collision, and 3.0% floor
termination. The best early mean gate count was only 0.139. Action-bound cost
remained approximately zero, showing that bounded commands alone prevent
saturation but do not provide a useful racing curriculum. Do not resume or
deploy a checkpoint from this run.

The incumbent remains `checkpoints/q2_aigp_transfer_best.pt`. Across four clean
pad-start evaluations it completed 92.19-95.31% of attempts; an additional
seed completed 96.88%. With the earlier deployment-noise model it completed
66.80-74.61%. Those results belong to the prior Isaac action/plant contract and
must not be presented as proof of performance under the newly measured plant
or the live simulator's online dynamics variation.

## Gated plant-morph curriculum

`scripts/campaign_plant_morph.py` adapts the intact incumbent instead of
compressing its output head. The scalar curriculum changes hard clamp to tanh,
body-rate limits, acceleration caps, thrust curve and cap, transport delay,
launch-pad pitch, and static DR together at alpha `0/.25/.5/.75/1`. Each stage
trains only after the prior stage passes a deterministic full-course pad-start
gate, and each stage is rejected if completion falls below its explicit floor.

Three independent checks informed the endpoints: git reconstruction of the
configuration that produced the checkpoint, direct inspection of the original
`EECS-106B-team2` rate controller and Iris configuration, and repeated Isaac
pad-start rollouts. The source confirms 3/3/3 rad/s targets, hard action bounds,
100 Hz control, instantaneous nominal rotor response when DR is disabled, and
reset-time plant randomization. The current source reproduces 78.1% completion
over 32 deterministic attempts at alpha 0. This is lower than the archived
92.19-96.88% measurements, so the campaign uses 75% as its first executable
gate and retains the archived discrepancy as an unresolved reproducibility
issue rather than relabeling the old measurement.

## Decision

Train at 100 Hz with a fast identified inner rate loop and explicit transport
delay. Do not replace the roll/pitch poles with the slower manual-flight affine
fit: that fit folds transport delay and held commands into one apparent pole.

The nominal Isaac plant is now:

| Quantity | Nominal | Episode randomization |
| --- | --- | --- |
| rate poles | 122.0 / 119.6 / 42.9 1/s | 0.90–1.08 / 0.90–1.10 / 0.90–1.05 |
| action delay at 100 Hz | 3 / 3 / 2 / 3 steps, R/P/Y/T | shared ±1 step |
| policy body-rate envelope | 1.65 / 1.65 / 1.30 rad/s | fixed action contract |
| acceleration clamp | 180 / 125 / 95 rad/s² | allocation and inertia DR supply variation |
| policy collective envelope | live command 0.00–0.71, about 0–4.82 T/W | 0.92–1.08 per-rotor gain |
| drag | 0.0493 1/m | 0.85–1.15 |
| inertia-equivalent scale | 1.0 | 0.90–1.10 |
| rotor blend at 2 ms | identified baseline | 0.12–0.23 up and down |

The policy rate contract is 15% above the largest human MAV fields. After the
identified deployment compensation it sends at most 0.639/0.640/0.577 in the
live roll/pitch/yaw fields. Collective sends at most 0.71, 10% above the human
maximum 0.646. These values stay in the measured central response and do not
depend on MAVLink clipping.

## Evidence hierarchy

1. The designed 423,665-tick, 78-run excitation campaign identifies causal
   delay, pole, and gain. Held-out rate R² is 0.989/0.989/0.998.
2. The new live envelope sweep identifies reachable rate, acceleration, and
   collective lower bounds on the current AIGP build.
3. Eleven completed human laps identify operational commands and achieved
   motion, but their 30 Hz attitude stream cannot identify an 8 ms loop.

## Live envelope sweep

`q2ppo/identify_control_envelope.py` sent fresh-reset, signed, isolated rate
fields at 100 Hz and retained native IMU telemetry. The ±2 rad/s field trials
completed their 0.2 s pulses without environment contact:

| Axis | ±0.2 field tail rate | ±0.8 field tail rate | ±2.0 field tail rate | clean peak rate | observed acceleration lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| roll | 0.48 | 2.04 | 5.77 | 6.44 rad/s | 291 rad/s² |
| pitch | 0.48 | 2.03 | 5.73 | 6.40 rad/s | 223 rad/s² |
| yaw | 0.41 | 1.78 | 5.26 | 6.37 rad/s | 142 rad/s² |

The ±3 field reached roughly 10.1 rad/s on each commanded axis, but the long
open-loop rotation caused contact or cross-axis motion. It proves additional
rate authority exists; it is not suitable for a clean single-axis fit.

Full collective produced 108.9 m/s² peak body-z specific force without an
environment collision, approximately 11.1 times gravity. This is an airframe
capability observation, not the training contract. Training deliberately stops
at command 0.71: enough to exceed every human demonstration slightly without
teaching a policy to depend on unrepeatable edge-of-envelope behavior. The
previous 3.6 T/W number remains useful as demonstrated use, not saturation.

Raw results:

- `q2ppo/outputs/aigp_control_envelope_quick.json`
- `q2ppo/outputs/aigp_control_envelope_max.json`

## Human envelope

Across 11 completed laps and 15,260 moving samples, command maxima were
0.55/0.55/0.495 rad/s and attitude-derived body-rate p99 was
1.44/0.70/1.30 rad/s. Human maximum collective command was 0.646. These are
demonstration coverage values, not airframe limits.

The recorded velocity estimate saturates at exactly 8 m/s, so it cannot report
maximum speed. Official gate distance divided by credited crossing time gives
a measurement independent of VIO: the fastest demonstrated complete segment
averaged 12.8 m/s. Therefore 12.8 m/s is a defensible achieved-speed lower
bound; maximum airspeed remains unidentified by these tests. A future speed
test must use gate timing or uncapped VIO, not `est.v`.

## Pad and launch

The official track already places the robot origin at z=0.841 m relative to the
track datum. Isaac now also reproduces the measured 17.8° nose-down pad pose
and initializes delayed control history at hover collective. Previously the
delay line contained zero action, which is not zero thrust after the nonlinear
collective mapping and created a synthetic launch impulse.

## Required checkpoint validation

Every candidate must be evaluated in four conditions: identified nominal,
identified delay jitter, full plant plus sensor randomization, and deterministic
pad start. Report gates per attempt, completion, collision/floor/flyaway cause,
lap time, commanded and achieved body-rate distributions, action saturation,
and speed from ground-truth Isaac state. Promote only a checkpoint that repeats
the result across at least four seeds and then survives repeated frozen-policy
AIGP flights.

The latent Gaussian action is transformed by `tanh` in both Isaac and the live
interface. This is smooth and bounded, with no dead clipped region. The reward
also penalizes latent magnitude beyond one so the actor retains modulation
instead of living in tanh saturation. Deployment sends the resulting fields
directly; it does not put another rate-response filter before the real plant.
