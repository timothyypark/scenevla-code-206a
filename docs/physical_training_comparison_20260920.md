# Declared physical-training comparison

> **2026-09-20 14:39 UTC direction supersedes earlier recommendations:** use
> Richik's Costa Mesa split-S two-lap track and Ben's physical gate asset.
> Train the learning policy with its commands passing through actual Betaflight.
> Earlier handoff-map and surrogate-controller results below are historical
> diagnostic evidence, not the current target or a zero-shot transfer claim.


Declared at 12:02 UTC, before continuation runs. These are software experiments
with ideal state estimation and calibrated corner projection. None qualifies
physical deployment.

The corrected nominal 80-iteration prefix uses seed 20260920, 1024 environments
and 128 policy steps per iteration. Early deterministic evaluation is unstable:
checkpoint 20 scores 43 gates in 128 first episodes, while checkpoints 40 and 60
score zero. Sampled training reward cannot select a deployable actor by itself.

Three continuation arms will start from the identical final prefix checkpoint,
with fresh optimizers, seed 20260924, 1024 environments and 300 iterations each.
All retain the actor/critic, reward, action, physics and observation contracts.
They save every 25 iterations. These are equal-transition comparisons; concurrent
wall-clock throughput is not treated as equal computational cost.

| Arm | Training plant and timing | PPO gamma at 50 Hz | Question |
| --- | --- | --- | --- |
| Nominal | Fixed measured candidate, clean timing | 0.990025 | Does longer nominal training improve deterministic performance? |
| DR | Declared physical priors and training-only paired recorder ages | 0.990025 | Does the existing evidence-bounded randomization improve held-out robustness? |
| Longer horizon | Fixed measured candidate, clean timing | 0.9975 | Does an approximately 8 s discount horizon improve chaining versus the approximately 2 s baseline? |

The horizon choice is a design hypothesis, not an identified physical quantity.
GAE lambda remains 0.9025 so this arm changes only gamma. Early episodes take
several seconds even to reach one gate from rest, motivating this comparison.
The DR arm is a joint robustness intervention; it cannot attribute improvements
to a single randomized parameter.

Checkpoint screening uses first episodes on the existing seed 20260921 approach
distribution and nominal clean plant. Screen checkpoints 0, 50, 100, 200 and 299;
select by course completions, then total gates, then mean episodic reward.
Retain every screened result, including failures. Additional diagnostics may
inspect a failure but must be labeled rather than replacing scheduled results.

Final selected actors are evaluated on additional seeds 20260922 and 20260923,
handoff starts, the declared randomized plant, and the held-out stressed timing
flight. The reserved timing flight remains a final evaluation after actor
selection. Whole-course completion is reported separately from isolated gates.
Actual SITL trials use the same exported normalization and integer MSP contract,
with fixed-start Isaac counterparts where needed to interpret disagreement.

### Amendment before continuation, 12:27 UTC

The three arms above did not start. A controlled PhysX experiment and 16 actual
Betaflight trials found that independent rotor-force clipping adds excessive
lift under the policy's rotation noise. The paired comparison uses sequential
CPU RNG calls, verified against recorded raw actions; the earlier batched-RNG
diagnostic cannot be used for paired cross-runtime inference. Actual firmware
also adds lift, so preserving collective is a conservative approximation, not
an exact identified mixer model. The high-noise trials spend up to 1.6% of the
post-transient samples below the static motor-fit command domain. A lower-noise
replication is running to assess this limitation.

The continuation comparison is revised before launching any arm:

| Arm | Allocation | Training plant and timing |
| --- | --- | --- |
| Clip control | Original independent rotor-force clipping, frozen source | Nominal clean |
| Preserve nominal | Preserve collective and scale differential rotor forces to feasible bounds | Nominal clean |
| Preserve DR | Same collective-preserving projection | Existing declared physical priors and training-only paired recorder ages |

All three start from the identical final prefix checkpoint `model_79.pt`, use
fresh optimizers, seed 20260924, 1024 environments, 128 steps per iteration,
128 iterations, gamma 0.990025, lambda 0.9025, and save every 16 iterations.
Each therefore adds 16,777,216 transitions. This is a warm start across a model
change for the two preserve arms; no new physical evidence is inferred from
the common prefix. The smaller fixed budget reserves time for actual SITL and
held-out evaluation before the eight-hour deadline. The gamma ablation is
deferred. Screen continuation checkpoints 0, 32, 64, 96, 127 on the declared
approach seed, retaining the original completion/gates/reward selection order.
The primary screen evaluates every arm on the identical frozen collective-
preserving nominal plant, including the actor trained with the original clipping
allocator. This avoids changing evaluation physics with the training arm.
Actual Betaflight remains the independent common transfer check.
All final evaluations described above remain required, time permitting; any
unfinished scope must be reported explicitly. No source used by a running arm
will be edited; every arm has a source manifest and completion hash check.

### Conditional horizon comparison, declared 12:48 UTC

If the three-arm comparison finishes by 14:30 UTC, the previously deferred
horizon hypothesis gets a separate equal-budget comparison. Both arms start
from **preserve-nominal checkpoint127**, irrespective of its validation rank,
with fresh optimizers, seed20260929,1024 environments,128 steps per iteration
and128 iterations. One retains gamma0.990025; the other uses gamma0.9975.
Lambda remains0.9025 and all other model, reward, optimizer and timing settings
remain identical. This isolates gamma after the allocator experiment instead
of changing both at once. Save every32 iterations; screen0,64,127 on the same
frozen nominal plant and seed20260921. Actual execution remains subject to the
campaign deadline; record any unstarted or unfinished scope explicitly.

The motivation is temporal: even initial gate approaches take several seconds,
and physical-course legs are substantially longer than the inherited simulator
task's legs. This is an optimization hypothesis, not a physical calibration.
Held-out seeds and reserved timing are evaluated after all eligible actors have
been selected; they are not used to choose the horizon or modify the actor.

Runs record source/configuration/checkpoint hashes and preserve the common
prefix. The campaign ends at 17:08:30 UTC; if a planned experiment cannot finish,
report its actual completed scope instead of substituting a projected result.

### Held-out execution schedule, declared13:11 UTC

The final runner freezes the best eligible scheduled checkpoint **within each
arm**, using the selection rule above, before launching any held-out evaluation.
It waits for both comparisons and their scheduled screens, up to15:30UTC. If
that deadline is reached, missing screens are listed explicitly and selection
uses only completed successful scheduled screens; late results cannot replace
an actor after held-out evaluation starts.

Each selected actor receives128 first episodes in each of six scenarios:
approach/reset-distribution seeds20260922 and20260923; handoff starts with
seed20260922; randomized plant with clean timing and seed20260922; stressed
timing with the nominal plant and seed20260922; reserved timing with the nominal
plant and seed20260922. Scenarios run in that order across all selected arms.
The randomized-plant case isolates plant variation from timing variation.
Two concurrent evaluators are allowed after GPU-capacity checks, with staggered
startup. No new evaluation launches after16:45UTC; every omission is recorded.
Held-out results never change the selected checkpoint or training configuration.

### Final actual-SITL schedule, declared 13:53 UTC

After the same immutable actor selection, each selected arm runs the four
existing fixed starts: approaches to gates 0, 1 and 2, and the handoff pose.
Each uses seed 20260922, a 90-second limit, clean timing, 22 V, the loaded motor
prior, and the already exercised `policy_eval_snapshot_03` observation/plant
adapter. Scenarios run across arms in that order. The exported normalization,
checkpoint and screen-report hashes must match the frozen selection.

Two additional handoff diagnostics follow every primary start: 20.8 V, motivated
by source E28's independent bag operating point outside the current DR range;
and the observed 24.49/36.90 ms motor-response hypothesis at nominal voltage.
These are model-sensitivity checks, not additional checkpoint-selection data.
They change one condition at a time and retain all failures and fit-domain
excursions. No new actual-SITL trial starts after 16:30 UTC; omissions remain
explicit. No aircraft is operated. Actual firmware coupled to an ideal-state
simulated plant does not establish physical transfer.
