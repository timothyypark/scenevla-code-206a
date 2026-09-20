# Organization review and proposed rework

Eight independent reviewers assessed the repository after the organization commit
was pushed as `f18b361`. A concurrent history rewrite produced local `ca592500`;
their committed trees compare identically. Later local training/reward edits are
outside this review. This is a plan, not an implemented second reorganization.

**Keep `/maps`, `/hardware`, and `/train`.** The directories make the intended
ownership clearer. The next work should repair executable contracts and remove
competing authorities before moving more files. No Hugging Face upload or API-key
setup is included; checkpoints remain local and Git-ignored.

## Review coverage

| Reviewer | Area | Report |
| --- | --- | --- |
| 1 | Packaging, imports and dependencies | [Packaging](01-packaging.md) |
| 2 | Maps, rails, USDs and geometry | [Maps](02-maps.md) |
| 3 | Hardware, dynamics and calibration | [Hardware](03-hardware.md) |
| 4 | Training commands and experiment outputs | [Training](04-training.md) |
| 5 | Tests, CI and validation environments | [Tests](05-tests.md) |
| 6 | SITL, ROS and runtime boundaries | [Runtime](06-runtime.md) |
| 7 | Documentation and onboarding | [Documentation](07-docs.md) |
| 8 | Git artifacts, cleanup and tooling | [Repository hygiene](08-hygiene.md) |

Each report distinguishes verified defects from proposed design improvements and
includes source locations. The sequence below consolidates overlapping findings.

## First: repair the supported workflows

1. **Fix launch and distribution defects.** Repair the curriculum trainer's
   repository root and stale subprocess target; invoke `-m train.skrl.train`
   with an explicitly selected interpreter. Stop immediately on a failed stage.
   Include `gatepose.yaml` in wheels and `extension.toml` in source distributions.
   Verify by rebuilding a wheel from an sdist, installing outside the checkout,
   and loading required resources. Keep model weights external.
2. **Make course/rail mismatches fail at load time.** The default Q3 rail names a
   different 28-target course than the selected 24-target splits map. Bind map
   identity, route and rail together; reject mismatched IDs/digests and invalid
   indices instead of clamping. Repair the absolute texture path embedded in
   the generic gate USD. Check binary USD dependencies as well as YAML paths.
3. **Repair CI and its advertised checks.** Replace the nonexistent `make validate`
   hook, align tools with Ruff/ty, and run an explicit offline test tier. Run each
   Isaac test module in a fresh process with a deadline and retained exit status.
   Missing requirements for an explicitly selected integration tier must be an
   actionable preflight failure. Report intentional skips separately.
4. **Remove destructive and misleading entry points.** Retire or replace the stale
   cleanup script before anyone uses it: its `rm -rf` can delete local ignored
   weights, which Git cannot recover. Honor environment reuse during setup.
   Unsupported training commands must identify themselves as diagnostics or fail
   clearly. Update checkpoint recovery instructions to accept caller-supplied
   local paths; `git lfs pull` does not provision ignored checkpoints.

These are small, independently reviewable changes. They should precede another
directory migration and do not require a new training campaign.

## Second: establish one owner for each contract

**Hardware:** keep Alex's measured YAML as physical authority, including credit
and source hash. Generate/apply USD mass, inertia and extents from that profile,
so action math and PhysX cannot drift. Retain physical rectangular inertia and
planner-adjusted single-arm inertia as distinct representations. Move active
motor/rate fit inputs from dated documentation into versioned calibration data;
keep frozen reports unchanged. Centralize conventions, and separate recorded
firmware settings from the actor's conservative command envelope. Competition
baselines keep explicit, separate profile IDs.

**Maps:** introduce one pure parsed course contract covering coordinate origin,
gate geometry, virtual targets, route sequence, alternatives, laps and finish
timing. Make scoring and Isaac scene construction adapters to that contract.
Supply aircraft clearance geometry as an input to scoring. Group course layouts
and compatible rails by family only after all consumers use the contract.

**Runtime:** extract the already-qualified transport, RC stream, recording and
firmware lifecycle from `run_sitl_stability.py`. Preserve its timing and motor
order assertions. Consolidate or explicitly retire the incompatible legacy ROS
SITL protocol. Keep numeric and Isaac backends distinct behind explicit state,
units and timing interfaces. Resolve dependency paths and ports into a session
configuration; avoid process-global import-path mutation.

**Training:** keep one discoverable dispatcher and thin backend entry points.
Group Betaflight train/evaluate/audit/reward code together, separate export, and
move validated pilot presets out of shell. Adopt one run manifest convention:
unique run ID, resolved configuration, seed, code/profile/course hashes, source
checkpoint and evaluation/export relationships. Preserve backend weight formats.

## Proposed final ownership

```text
maps/                       course contracts, geometry, assets, source provenance
  courses/<family>/         layouts and explicitly matched rails
hardware/                   trusted profiles, drone USDs, calibration, plant math
  adapters/                 Isaac and external numeric-model conversions
  analysis/                 identification and evaluation commands
train/                      CLI, presets, backend trainers, evaluation and export
drone_racer/
  runtime/                  session lifecycle, transport and simulation adapters
  envs/, mdp/               Isaac task integration
  interfaces/, ros/         policy and ROS adapters
  perception/, vio/         inference and state-estimation components
tests/                      explicit offline, native/SITL, recorded and Isaac tiers
scripts/                    setup and validation launchers
docs/                       current runbooks and labeled historical evidence
```

Do not create every suggested subdirectory merely for symmetry. Extract shared
code when there is a clear owner and a demonstrated dependency to simplify.
Keep package initializers inert and task registration explicit.

## Completion checks

- Clean installed-package resource access, supported CLI help and command
  construction work from a different working directory.
- Pure map/hardware/adapter imports do not launch Isaac or parse application CLI
  arguments; dependency profiles describe the actual supported runtimes.
- Trusted YAML, native plant and GPU PhysX agree on physical parameters and
  independently checked rotor/axis signs. Existing C/Torch parity remains intact.
- Scoring and scene geometry agree on station, lap and finish behavior; an
  incompatible rail is rejected before a rollout.
- Offline CI is reproducible without sibling repositories or private recordings;
  optional native/SITL/GPU tiers have explicit prerequisites and bounded execution.
- Current docs agree about physical authority, runtime setup and local checkpoints;
  frozen provenance/hashes remain unchanged. No secrets or generated checkpoints
  enter Git, and setup/cleanup preserves existing local data by default.

## Validation of the pushed baseline

The organization change passed 106 offline checks (one recorded-data skip),
11 native-plant/SITL checks, one physical-training GPU integration and four course
GPU checks. The native comparisons use Alex's profile. Ruff/ty passed on changed
core implementation scope; a wheel was built and representative maps, hardware,
calibration and training resources were verified without checkpoint inclusion.
The reviewers subsequently identified the omitted perception configuration above.

One initial live MSP check timed out and passed when rerun separately. A combined
Kit run hung after the body test; isolated physical-training/course runs passed.
This supports the process-isolation work above. These results validate the stated
software checks, not aircraft flight readiness or fresh-clone completeness.
