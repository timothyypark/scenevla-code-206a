# Agent guidelines — isaac_drone_racer_aigp

This checkout owns the Isaac/AI-GP training and ROS observation pipeline. Read
`docs/aigp_baseline.md` and `docs/measured_plant_retraining.md` before changing its
plant or actor contract. Keep AI-GP simulator identification, physical Archer B2
blackbox estimates and the surveyed physical-course map distinct. A simulator
checkpoint is not evidence of zero-shot physical transfer.

Alex’s `hardware/archer_b2.yaml` is the trusted physical authority. Use its
6/11 ms loaded motor lag, rectangular physical inertia and 0.54/0.41 delivered
authority factors. Credit Alex; the source planner’s adjusted single-arm inertia
is metadata, not the PhysX inertia. Earlier unresolved-lag notes below are history.

The props-off ~0.13 s motor time constant recorded as an open contradiction in
`docs/overnight_validation_20260920.md` is falsified for the loaded in-flight
case: `/motor/telemetry` in the `sysid_*` bags bounds the command→RPM response
at ≤20 ms, its 49 Hz resolution floor. That bound does not resolve the true
constant, which needs the 2 kHz blackbox. Data, method and the fitted
command→RPM map are in
`../audits/sysid-actuator-handoff-20260920/HANDOFF.md`.

Use `uv` for all Python interactions, including `uv run`, `uv add` and `uv pip`
when targeting the existing Isaac interpreter. Preserve the required Isaac/ROS
runtime version; use modern lower-case annotations, `X | None`, `collections.abc`
protocols and `pathlib` in code compatible with that runtime. Type signatures and
class attributes, using assertions to narrow ambiguous internal types.

Update README.md when adding features or workflows. Use `uv run ruff format`,
`uv run ruff check` and `uv run ty check` on the applicable scope. New tests must
be PyTest integration tests spanning actual components. Check `nvidia-smi` for
free GPUs and run GPU-capable tests there without interrupting other workloads.
Do not add tests for configuration-only `llm_rl_generalization/experiments/`.
Preserve unrelated local work and do not operate aircraft as a software check.

## Code generation principle

The basic principle for code generation is to MINIMIZE the total cognitive load
of reading and editing code. In practice:

1. Code should be simple, easy to read, and not repeated across the codebase.
   When coding, look hard for abstractions that encapsulate multiple similar
   code blocks.
2. Minimize the number of unnecessary abstractions.
3. Code should be as efficient as possible given these constraints.
4. Functions should be as pure as possible.
5. Minimize the number of code paths in each function or computation. In
   practice: do not have arguments that can be `None` (or multiple types),
   which force special-casing.
6. Avoid overly defensive programming and do not raise exceptions. Errors are
   usually easy to trace when they happen. If you must ensure a precondition,
   strongly prefer `assert`.
7. Minimize the number of private classes/methods/functions/attributes/
   constants — ideally to zero.
8. There is always one version of the code. Do NOT worry about backward
   compatibility or deprecation, ever. When editing, imagine: "what would this
   code look like if I had designed it with this in mind from the start" — then
   go do that.
