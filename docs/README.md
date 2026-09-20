# Technical references

- [Betaflight policy training](betaflight_policy_training.md): active Costa Mesa workflow.
- [Costa Mesa pilot](pilot_costa_mesa.md): learning-free pilot runs behind `make pilot`.
- [Bag localization audit](bag_localization_audit.md): offline reconstruction and withheld real-data checks.
- [Physical training contract](physical_training_contract.md): plant, camera and observation conventions; its handoff-course experiment is historical.
- [Validation log](overnight_validation_20260920.md): recorded evidence and unresolved assumptions.
- [Warp dynamics](warp_dynamics.md): GPU dynamics implementation.
- [Eight-reviewer organization plan](reviews/20260920/README.md): prioritized repairs and proposed ownership boundaries.

The root [README](../README.md) describes package ownership and current commands.
Superseded campaign scripts, imported Rohan experiments and duplicated perception
packages were purged. They remain in remote history at `origin/aigp` commit
`45b1779`; retrieve individual files with `git show 45b1779:path/to/file`.
Calibration provenance and `validation_20260920/` evidence are retained.
