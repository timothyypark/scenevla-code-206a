# Nighttime net asset bundle

This directory contains the assets required to run and rebuild the nighttime-net
simulation. Large files are tracked by Git LFS; `manifest.json` records their
SHA-256 checksums and byte counts. The source exports and cleaned PLYs were copied
from the local drone reconstruction project without modifying their contents.

The active objects are the **50,000-Gaussian training-cap** versions from
`drone-reconstruction/outputs/isaac_sim_cap50000`. Cleanup retains **45,398 dog**
and **47,603 dinosaur** Gaussians; the cap is not a promise of exactly 50,000
retained points. [capped_objects_source.json](capped_objects_source.json) records
the exact copied files and hashes. The corresponding `isolated.ply` files from
`outputs/<name>_3dgut_mcmc_cap50000/ply/` are the active rebuild inputs.

The combined runtime contains **1,093,001 Gaussians**: the unchanged 1,000,000-point
nighttime background plus those two cleaned objects. Object maximum spans remain
1.524 m for the dog and 1.0668 m for the dinosaur; their configured positions,
yaws and gate layout are unchanged. New source collision proxies and normalization
transforms accompany the new visuals. Older high-count versions remain in Git/LFS
history at `638b66b`; no duplicate high-count assets are shipped in this checkout.
See [runtime verification](../../../docs/vla/capped_objects.md) for results.

| Directory | Contents |
| --- | --- |
| `exports/` | Original nighttime, dog, and dinosaur USDZ visuals, simulation USDs with collision proxies, and source metadata. |
| `inputs/` | The trained nighttime PLY and the two cleaned object PLYs used to generate the combined scene. |
| `runtime/` | The combined NuRec USDZ and its scale, placement, source-hash, and exporter provenance. |

The original metadata in `exports/*.json` retains historical workstation paths.
They document provenance; the loader and rebuild command do not resolve those
paths. Active source paths are relative to this bundle. Photographs, COLMAP
reconstructions, and training checkpoints are not needed to run or recombine the
splats and are not included. Retraining from photographs is outside this bundle.

After cloning, fetch and verify the actual LFS content:

```bash
git lfs install
git lfs pull
uv run --no-project --python 3.11 python -m drone_vla.assets
```

`scripts/setup_vla.sh` verifies the bundle before building the pinned Betaflight
SITL dependency. Select an existing Isaac Sim 5.1 / Isaac Lab 2.3.1 interpreter with
`ISAAC_PYTHON`, or use the repository's `vendor/env_isaaclab5` installation. The
existing workstation's sibling runtime is a fallback, not a requirement.

To rebuild after changing `configs/vla/nighttime_net.json`:

```bash
scripts/prepare_vla.sh
```

This fetches the public NVIDIA 3DGRUT source at commit
`bb203b1fa990e044412396483d4dbc1f3164ae02` into ignored `external/3dgrut`, then
uses the Python 3.11 environment locked in `tools/splat_export/uv.lock`. Export
runs on CPU and does not install or modify Isaac. The script updates the runtime
USDZ, its provenance, and the bundle checksums. Previous local composites move to
ignored `outputs/splat_asset_backups`. Stage the new asset and metadata together.

For a comparison that leaves the distributed runtime asset unchanged:

```bash
scripts/prepare_vla.sh --output outputs/rebuilt/nighttime_net.usdz
```

USDZ container timestamps can change between exports, so bit-for-bit archive
identity is not promised for a rebuild. The checked-in runtime hash identifies
the exact distributed asset; source hashes and transforms identify its inputs.

Commit `.gitattributes` with these files. A regular `git push` uploads referenced
LFS content through the LFS pre-push hook. Collaborators need repository access,
Git LFS, and access to the private pinned flightstack dependency for flight.
GitHub must also have sufficient LFS storage and download allowance for the
approximately 516 MB current bundle (historical LFS versions still consume remote
storage). See [GitHub's LFS setup instructions](https://docs.github.com/en/repositories/working-with-files/managing-large-files/configuring-git-large-file-storage).
