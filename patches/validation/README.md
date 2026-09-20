# Historical endurance reproduction

`sitl_endurance09_source.patch` reconstructs the exact four-file Python/C
harness used by the first successful 1800-second run from repository commit
`50a225a`. It removes only the later per-field timing instrumentation; it does
not change the physics, samples or watchdog. The patch was applied to files
read from that commit, and all four resulting SHA256 values were checked
against the completed run's input manifest.

Use a separate historical worktree; this is an experiment reconstruction,
not an instruction to replace the current branch's implementation:

```bash
git worktree add --detach /tmp/aigp-endurance09-repro 50a225a
git -C /tmp/aigp-endurance09-repro apply /absolute/path/to/sitl_endurance09_source.patch
```

The tested local run and every source/dependency hash are retained in
[`sitl_endurance09.json`](../../docs/validation_20260920/sitl_endurance09.json).
The [archived dependency sources and EEPROM](../../artifacts/validation_20260920/README.md)
allow reconstruction without relying on subsequently edited sibling checkouts.
All extracted hashes and an actual 30-second flight using that archive passed;
this packaging check does not replace the original endurance experiment.
Its local artifact directory is
`logs/validation_20260920_090830/sitl_lockstep_endurance_09/`. The qualified
configuration uses Python 3.12.3, NumPy 2.5.3, Torch 2.6.0+cu124, the recorded
controller EEPROM, and the phase-aligned pinned Betaflight patch described in
[`../betaflight/README.md`](../betaflight/README.md). The firmware dependency
hash identifies the exact tested binary; a new compiler/build needs its own
runtime qualification.

From the historical worktree, with the retained local dependency snapshots:

```bash
NUMPY_MADVISE_HUGEPAGE=0 \
PYTHONPATH=/absolute/campaign/dependencies/numeric:/absolute/campaign/dependencies_recorded_02/sitl \
taskset -c 8,10,12,22 \
uv run --no-project --python /path/to/analysis/python python \
  drone_racer/interfaces/run_sitl_stability.py \
  --flightstack-sitl /absolute/campaign/dependencies_recorded_02/sitl \
  --source /absolute/campaign/runtime_snapshot_08/firmware \
  --eeprom /absolute/campaign/sitl_recorded_profile_validation_02/eeprom/eeprom.bin \
  --model docs/validation_20260920/motor_response_candidate.json \
  --output /absolute/path/to/a/new/output/directory \
  --duration 1800 --physics-dt 0.000125 --lockstep --rate-telemetry \
  --port-offset 4400
```

The port offset must be unused; the harness rejects an occupied listener.
CPU affinity is not exclusive core ownership. A repeat still needs to pass
the unchanged 50ms watchdog and tracking criteria. After successful shutdown,
run the current `drone_racer/interfaces/audit_sitl_trace.py --run RUN --output NEW`
through `uv` to read every stored flight/internal-rate value, verify ZIP CRC,
check clock spacing, and independently recompute the tracking metrics.

This result covers the stated frozen configuration on the observed shared
host. New buffer-local mapping, prefault and CPU-pinning variants remain
separate experiments. It does not qualify learned policy performance or
physical transfer.
