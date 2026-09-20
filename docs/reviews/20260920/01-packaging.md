# Packaging, imports and dependency architecture

Reviewed commit `f18b361`; scope is packaging and module boundaries. Read `AGENTS.md`. No implementation changes, installations, network access or GPU jobs. Checks used an existing interpreter through offline `uv`, static inspection, and the already-built wheel.

## What works

The domain names `maps/`, `hardware/` and `train/` are understandable, and setuptools explicitly includes all four import roots (`setup.py:26`). Hardware calibrations, native C source, map files and USD assets have explicit package-data rules (`setup.py:46`). The inspected wheel contains representative hardware and map resources. `train/__main__.py:7` gives users one discoverable command dispatcher without immediately booting Isaac. Isaac/torch/skrl versions are deliberately pinned in provisioning (`setup.sh:39`, `setup.sh:65`), and the separate analysis runtime acknowledges the NumPy incompatibility (`scripts/validation/requirements.txt:1`).

## Prioritized findings

1. **P1 — Verified distribution omissions; source rebuild consequence inferred.** `setup.py:47` includes only `envs/agents/*.yaml` under `drone_racer`; `drone_racer/perception/gpn.py:52` reads the adjacent `gatepose.yaml`. The built wheel `/tmp/aigp-package-check/isaac_drone_racer-0.1.2-py3-none-any.whl` contains the model Python implementation but omits that YAML. The default installed GatePoseNet configuration therefore cannot load; external `GPN_PKG_DIR` can supply it. Separately, `setup.py:21` unconditionally reads `extension.toml`, which is absent from the existing generated `isaac_drone_racer.egg-info/SOURCES.txt`. This predicts failure rebuilding a wheel from the sdist; I did not perform that rebuild. Include build metadata and runtime resources explicitly, then check both distribution formats. Weights may remain external as documented.

2. **P1 — Verified relocation break in curriculum orchestration.** `train/skrl/train_curriculum.py:44` walks three levels upward, now reaching `/home/ckwolfe/AIGP`; line 46 still targets `drone_racer/rl/skrl/train.py`. Read-only evaluation confirms that trainer path does not exist. Lines 116 and 125 also derive the interpreter and `PYTHONPATH` from the wrong root. This is a retained runnable workflow, not merely stale documentation. Invoke the trainer with the selected interpreter and `-m train.skrl.train`, and make run-output paths explicit. Audit remaining repository-relative subprocess launchers after relocation.

3. **P2 — Verified dependency declarations do not describe the supported workflows completely.** Base dependencies include Isaac-oriented packages and skrl (`pyproject.toml:14`, `pyproject.toml:27`), while SciPy is only an `analysis` extra (`pyproject.toml:38`) despite direct imports in the active course and policy adapter (`maps/course.py:8`, `drone_racer/interfaces/physical_policy_adapter.py:15`). `viser` and `ultralytics` have no declared extras despite imports in `drone_racer/viz/app.py:33` and `train/train_yolo_gate.py:16`. Another trainer imports `q2perception` after injecting two machine-specific directories (`train/train_yolo_in_loop.py:112`). Existing working environments can mask these gaps; no clean-environment import failure is claimed. Define complete supported profiles and identify external workspace dependencies explicitly instead of depending on incidental installs.

4. **P2 — Design boundary weakness, not demonstrated runtime failure.** Importing `drone_racer` eagerly registers environments and suppresses every `ImportError` (`drone_racer/__init__.py:32`). Consequently, pure consumers can acquire unrelated registration side effects, and future internal import defects can be hidden. Lower-level domains already point back upward: allocation imports a simulator utility (`hardware/dynamics/allocation.py:17`), and course geometry imports `drone_racer.randomization` (`maps/course.py:10`). Prefer inert package initializers, explicit environment registration, and pure helpers owned by the domain using them. Separate Isaac scene construction from geometry without duplicating either implementation.

## Recommended boundaries

Keep the recently established root directories; another wholesale move is unnecessary. The four generic import names create a potential collision risk, but no actual collision was found, so renaming them is a lower-priority preference.

```text
hardware/                 measured profiles, resources, pure plant math
maps/                     resources, geometry, crossings, procedural sampling
drone_racer/envs/, mdp/    Isaac adapters and explicit task registration
drone_racer/interfaces/   SITL and deployment adapters
drone_racer/perception/   inference and declared model configuration resources
train/                    orchestration, framework trainers, actor export
requirements/             separate Isaac, analysis, viewer/perception profiles
```

Adapters and trainers depend on domain code; domain code should not depend on Isaac adapters or trainer internals. Resolve packaged resources through their owning package, and keep mutable outputs outside installed package directories.

## Implementation sequence and acceptance

1. Complete package-data/build-file declarations. Build sdist, rebuild wheel from it, and verify resource access from an installed wheel outside the checkout.
2. Repair subprocess module invocation and interpreter selection. Exercise curriculum command construction without launching Isaac; ensure trainer and output locations are valid from another working directory.
3. Define runtime profiles and document external numeric/SITL dependencies. Validate imports and command help in each profile; preserve Python 3.11/NumPy <2 for Isaac and the separate analysis runtime.
4. Make registration explicit and remove upward dependencies from pure domain helpers. Check pure imports with Isaac absent, then run existing registration and integration checks in the supported Isaac environment. Reuse the established physical/SITL checks for behavior preservation.
