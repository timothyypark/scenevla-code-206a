# Review 08 — repository hygiene and tooling authority

Scope: read-only inspection of the current working tree; no cleanup, Git/index/ref mutation, network access, credentials, or GPU work. Concurrent history changes mean this is a file-level review, not a certified inventory of the pushed commit.

## Strengths

The new ownership map clearly keeps `maps/`, `hardware/`, and `train/` at the top level (`README.md:14`). Measured calibration evidence is distinguished from generated runs and raw bags (`README.md:29`). The explicit local-only checkpoint policy preserves calibration NPZ files and defers Hugging Face credentials (`README.md:48`). The validation dependency archive supplies hashes and separates historical endurance evidence from its reproduction (`artifacts/validation_20260920/README.md:3`).

## Prioritized findings

1. **P1 — Retire the stale destructive cleanup script.** `scripts/cleanup_remove_stale.sh:3` promises all removals are tracked/recoverable, but line 38 recursively deletes an ignored local checkpoint directory. The script incrementally stages unrelated tooling, training, maps, hardware, and test deletions (lines 11–73); a missing path or modified tracked file can stop it after partial mutation. Its “unreferenced” rationale also admits environment-variable consumers at line 43. Remove this obsolete executable through a reviewed patch. If a future cleanup needs automation, require an explicit, current manifest and a read-only inventory first; never delete local weights as part of source cleanup.

2. **P1 — The configured commit/CI path is broken and contradicts project policy.** `.pre-commit-config.yaml:65` invokes `make validate`, which has no target in `Makefile:8`. The same configuration applies Black, Flake8, and isort while `AGENTS.md:29` requires Ruff and ty. `.github/workflows/pre-commit.yaml:6` still limits push checks to `master`. Replace the legacy configuration with one lightweight Ruff/ty authority and a deliberate integration-test job. Do not remove all `.github/` simply because this workflow is obsolete; its license header is separately consumed at `.pre-commit-config.yaml:59`.

3. **P1 — Setup's preservation switch does not preserve the environment.** `setup.sh:27` honors `KEEP_VENV`, but line 35 unconditionally passes `--clear` to `uv venv`. Paths also depend on the caller's working directory (lines 14–17), and an existing IsaacLab checkout bypasses any tag verification (lines 48–50). Anchor paths to the script directory, make destructive recreation explicit, and verify the existing checkout against the declared pin. Replace direct `pip`/`python` calls (lines 56, 71–72) with the mandated uv invocation.

4. **P2 — Checkpoint policy needs one small, testable rule set.** `.gitignore:3` and lines 80–83 contain overlapping checkpoint exclusion/reinclusion rules, while `.gitattributes:13` and line 16 still route PT/ONNX model files to LFS. Ignore rules do not remove previously tracked objects, and forced additions still receive those LFS attributes. Consolidate the checkpoint directory rules and document whether README exceptions are intended; remove obsolete model-specific LFS rules while retaining the deliberate scene-asset policy. Keep checkpoint storage local, retain calibration NPZ tracking, and do not introduce Hugging Face/API authentication.

5. **P2 — Historical evidence needs an explicit boundary from current paths.** `artifacts/validation_20260920/README.md:25` calls removed `drone_racer/tracks/aigp_handoff.yaml` the current physical course. Meanwhile `README.md:30` intentionally preserves evidence's original paths/hashes. Correct navigational prose to current ownership and label historical command/path records as immutable evidence. Do not globally rewrite JSON manifests or delete dated evidence as generated clutter.

6. **P2 — Package metadata has competing authorities.** `setup.py:11` promises one metadata source, but `pyproject.toml:10` supplies different author/maintainer values from `extension.toml:11`; the latter still names the private repository at line 14. Choose canonical package metadata in `pyproject.toml`, with extension-specific metadata clearly separated. Preserve the Isaac version contract during consolidation.

## Target layout and migration

Keep domain ownership in top-level `maps/`, `hardware/`, and `train/`. Root configuration owns installation, formatting, typing, and CI. `scripts/` contains supported operational entry points; reviewed source deletions belong in commits, not leftover one-shot scripts. `hardware/calibrations/` owns measured inputs; `docs/validation_<date>/` and `artifacts/validation_<date>/` retain cited evidence; ignored run directories and `checkpoints/` hold generated/local material.

Migrate tooling and cleanup removal first, then setup semantics, then ignore/metadata consolidation. Acceptance: inspect staged paths for unintended deletions; verify ignore behavior for checkpoint README, NPZ actor, calibration NPZ, USD, and generated run; inspect tracked model inventory without changing local files; check hook command expansion and scoped Ruff/ty; check setup paths and preservation using a stubbed shell harness; verify documentation links and retained archive hashes. No GPU retraining or credential setup is required.
