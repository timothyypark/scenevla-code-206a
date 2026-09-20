# Validation dependency archive

`sitl_dependencies.tar.gz` preserves the small Python dependency snapshots and
recorded-controller EEPROM used by the campaign. It contains 37 files, with
per-file SHA256, original paths and sizes in `sitl_dependencies.json` and the
archive's own `manifest.json`. Thirty-two files are directly covered by the
successful 1800-second run's input manifest; the other five are the package's
four YAML assets and the flightstack license. Existing source/license text is
retained. No raw flight recordings or firmware binary are included.

From the repository root:

```bash
sha256sum -c artifacts/validation_20260920/sitl_dependencies.sha256
mkdir -p /tmp/aigp-validation-dependencies
tar -xzf artifacts/validation_20260920/sitl_dependencies.tar.gz \
  -C /tmp/aigp-validation-dependencies
```

The extracted `numeric/` and `sitl/` directories belong on `PYTHONPATH` for
the validation harness. The EEPROM is `recorded_controller/eeprom.bin`.
Use [`patches/validation/README.md`](../../patches/validation/README.md) for the
historical harness reconstruction and the pinned firmware build. The archived
numeric YAML assets preserve an earlier package snapshot; the physical training
course is the current `drone_racer/tracks/aigp_handoff.yaml`.

All extracted file hashes were verified, then the reconstructed harness ran
an actual 30-second Betaflight/plant flight using these extracted dependencies.
It passed the unchanged watchdog/tracking criteria, shutdown, input-integrity
checks and full archive audit. The
[reproduction report](../../docs/validation_20260920/sitl_dependency_reproduction.json)
retains exact results. This short run validates packaging and integration;
the original 1800-second evidence remains a distinct experiment.
