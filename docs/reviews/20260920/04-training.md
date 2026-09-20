# Review 04 — Training commands and experiment structure

Scope: pushed revision `f18b361`; static inspection only, no Isaac launch, training, GPU work or network. Read `AGENTS.md`. Keep the requested root `maps/`, `hardware/`, and `train/` directories.

## Strengths

- `train/__main__.py:7` gives the training package a small, discoverable command registry; dispatch is delayed until a command is selected (`:28`). `setup.py:34` includes it in the distribution. This is a useful foundation, without another framework.
- Backend-specific implementation already has sensible homes in `train/rsl_rl/` and `train/skrl/`.
- Betaflight training distinguishes warm start and resume, records arguments and hashes (`train/train_betaflight_policy.py:202`), and rejects reuse of an existing output directory (`:172`). Paired evaluation saves concrete commands and actor hashes (`train/evaluate_betaflight_training.py:192`). Preserve these practices.
- Both Isaac trainers persist resolved environment and agent configuration (`train/rsl_rl/train.py:166`, `train/skrl/train.py:161`); RSL-RL also captures repository state (`train/rsl_rl/train.py:156`).

## Verified findings

1. **High — curriculum relocation is incomplete.** `train/skrl/train_curriculum.py:44` ascends three directories from `train/skrl`, resolving to `/home/ckwolfe/AIGP`, outside this repository; `:46` still points at the removed `drone_racer/rl/skrl/train.py`. The interpreter, working directory and output discovery inherit the wrong root (`:45`, `:116`, `:127`). Verified with filesystem path resolution; did not execute a stage. Additionally, unsuccessful stages can retain the previous checkpoint and eventually print completion (`:146`, `:165`). Repair before advertising curriculum as a supported workflow.

2. **Medium — unsupported experiments are presented as trainers.** `train/train_yolo_in_loop.py:141` says fine-tuning is not wired and returns success (`:145`), after requiring private absolute checkout paths (`:112`). `train/train_yolo_gate.py:49` actively trains a detector, contrary to the ownership statement in `train/README.md:27`. Separate detector ownership from this repository's perception-in-loop policy diagnostics; rename the latter to describe the implemented check, or finish its training path before exposing it as training.

3. **Medium — the pilot workflow still owns configuration in shell.** `Makefile:34` delegates to `scripts/run_pilot_costa_mesa.sh`, which defines substantial environment and controller/sensor configuration (`:24`, `:36`, `:43`) and invokes Python directly (`:50`). This bypasses the documented `uv` launcher and leaves the advertised standalone Python command without the named validated presets. The `|| true` on `:51` also masks pipeline failures. Move those presets and orchestration to Python/configuration; shell should be a thin optional convenience.

4. **Medium — there is no shared run identity/output contract.** RSL-RL and skrl independently construct second-resolution Pacific-time directories (`train/rsl_rl/train.py:113`, `train/skrl/train.py:149`); Betaflight accepts explicit output paths. Meanwhile `drone_racer/utils/run_output.py:54` promises an `output/` layout but has no training callers, and `train/rsl_rl/train.py:19` claims a `WANDB_DIR` export absent from that trainer. These competing conventions complicate locating provenance and linking evaluation/export to a run. Preserve backend checkpoint formats while standardizing run identity, explicit destination, timezone and provenance.

## Minimal target layout

Keep `train/__main__.py`, `train/rsl_rl/`, and `train/skrl/`. Group Betaflight training, paired evaluation, learning audit and rewards under `train/betaflight/`; place shared actor packaging/export commands under `train/export/` while retaining backend-specific converters beside their backend. Add `train/presets/` for named pilot/curriculum inputs. Keep reusable simulators/interfaces in `drone_racer/`, and shell launch/environment setup in `scripts/`. Choose one documented gitignored run root with manifest, resolved configuration, checkpoints and evaluation/export references; no need to relocate historical evidence.

## Rework steps and acceptance

1. Repair curriculum paths and failure propagation; verify its generated command, interpreter and working directory resolve inside a temporary checkout without starting Isaac. Verify a failed child stops the curriculum.
2. Inventory supported commands; reconcile README, dispatcher and detector ownership. Every supported command's help must terminate without launching the simulator; unsupported training must not report success.
3. Move pilot presets into the Python entry point, retaining current values; compare generated arguments/environment against existing exact/live/visdr modes. `make pilot` should use the same `uv` module path.
4. Adopt a small shared run manifest/path helper, preserving existing backend configuration dumps. Check explicit run destinations, distinct simultaneous run IDs, captured seed/config/input hashes, and evaluation/export links to their source checkpoint. Update documentation and relevant integration checks; defer actual GPU validation to separately authorized execution.
