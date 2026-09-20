# Declared physical-training comparison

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

Runs record source/configuration/checkpoint hashes and preserve the common
prefix. The campaign ends at 17:08:30 UTC; if a planned experiment cannot finish,
report its actual completed scope instead of substituting a projected result.
