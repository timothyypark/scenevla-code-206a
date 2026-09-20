# Reviewer 07 — documentation and onboarding

Reviewed commit `ca5925002709566ba207c2e3ecc62a000f43f19f` (HEAD when inspected), which advanced beyond the requested `f18b361`. The unrelated working change in `train/rewards.py` was excluded. Read-only review except this report; no GPU jobs, network, code edits or commits.

## Strengths

- `README.md:10` gives a useful responsibility map, including the intended root `maps/`, `hardware/` and `train/` ownership. Keep those locations.
- `hardware/README.md:3` credits Alex and clearly separates measured physical inertia from adjusted planner inertia. `docs/aigp_baseline.md:59` correctly labels unloaded results as provenance.
- `README.md:74` distinguishes recorder timing from estimator latency; `docs/betaflight_policy_training.md:21` carefully scopes native-firmware simulation versus Isaac and physical transfer.
- Historical reproduction has real provenance: `patches/validation/README.md:3` identifies a commit, reconstruction patch and checked source hashes.

## Findings

1. **High — incompatible ROS shell instructions.** `drone_racer/ros/README.md:36` tells users to source system Humble in the Isaac environment, with commands at lines 40 and 111. `setup.sh:77` explicitly prohibits that combination and explains the bundled Python 3.11 ROS runtime and separate-shell arrangement. The ROS guide also bypasses required `uv` execution at lines 43, 64 and 113 (`AGENTS.md:22`). Publish one supported two-shell recipe and link to it from all launch instructions.

2. **High — active training guidance contradicts trusted physical authority.** `docs/betaflight_policy_training.md:97` describes pitch authority as unmeasured and fixed at 1, while `AGENTS.md:9` and `hardware/README.md:17` establish Alex's measured 0.54/0.41 factors. Current sampling scales both measured factors by 0.8–1.2 (`drone_racer/interfaces/evaluate_sitl_policy.py:95`). `docs/physical_training_contract.md:47` still presents 0.315/s drag and 0.5/1 authority as nominal, despite its introductory banner only superseding course/controller choices. Preserve historical results but explicitly mark their parameter tables as frozen historical configurations; link current parameters to Alex's profile. Do not reinterpret or replace his measurements.

3. **High — fresh-clone pilot onboarding promises unavailable weights.** `docs/pilot_costa_mesa.md:44` says `git lfs pull` supplies GateNet/Q2 weights. `checkpoints/README.md:3` says they are local, ignored artifacts and new clones must provide them; tracked checkpoint files are only README/ignore files. `scripts/run_pilot_costa_mesa.sh:56` repeats the obsolete recovery advice. Document the required caller-supplied checkpoint path, format and verification hash, then demonstrate the `GATENET` override. Storage migration remains deferred.

4. **Medium — current operation and frozen campaign instructions overlap.** `train/README.md:8` says all commands use Isaac's pinned runtime, but `docs/betaflight_policy_training.md:53` specifies a CPU analysis interpreter and links to historical reproduction, whose qualified runtime is Python 3.12.3 (`patches/validation/README.md:26`). Its runnable example also embeds an expired deadline (`docs/betaflight_policy_training.md:68`), despite no implicit deadline being intended (`README.md:54`). Separate required current runtime/dependencies from historical qualification; make the default launch example omit the optional deadline.

5. **Medium — discovery lacks authority/status labels.** `docs/README.md:3` indexes six references but omits the two documents required by `AGENTS.md:4`. Its “unresolved assumptions” label at line 7 points into a long historical log containing the superseded props-off contradiction (`docs/overnight_validation_20260920.md:43`). Readers need an explicit current-authority entry, historical labels and links to superseding decisions. `README.md:136` additionally requires GPU 0 while `AGENTS.md:30` requires selecting free GPUs; document free-device selection without launching work on an occupied device.

## Target hierarchy and staged repair

1. Keep root README as entry point: ownership, supported runtime matrix, prerequisite/checkpoint checklist, minimal launches, verification and links. Keep domain references in root `maps/`, `hardware/`, `train/`.
2. Make `docs/README.md` the complete index with **current workflow**, **reference contract**, and **historical evidence** labels. Maintain one current Betaflight runbook, one pilot runbook and one ROS runbook. Add current-authority banners to old contracts/logs without rewriting evidence or moving hashed artifacts.
3. Repair conflicting recipes and checkpoint/deadline examples first; then align parameter statements, indices and launch-helper messages.

Acceptance: all relative links resolve; documented entrypoints exist; CPU-safe help/dry-run checks validate commands; no example embeds a campaign deadline or promises ignored weights; runtime recipes agree; current physical claims cite Alex; historical records retain original hashes and context. This review did not execute runtime checks.
