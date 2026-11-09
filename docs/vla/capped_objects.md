# Active 50k-capped dog and dinosaur

The simulator now uses the `drone-reconstruction` project's 50,000-Gaussian-cap
training runs. Their cleaned exports replace the previous high-count dog/dinosaur
at the existing active paths; no launch flag is needed. Both the default scene and
the stacked-gate scene use the new combined runtime.

| Gaussian centers | Previous | Active |
| --- | ---: | ---: |
| Dog, after cleanup | 486,070 | 45,398 |
| Dinosaur, after cleanup | 685,297 | 47,603 |
| Nighttime background | 1,000,000 | 1,000,000 |
| Combined runtime | 2,171,367 | 1,093,001 |

50k is the **training cap**. Cleanup removes background/outliers, leaving fewer than
50,000 centers in each shipped object. The current 14-file runtime/rebuild bundle
occupies 516,002,467 bytes. Previous versions remain retrievable from Git/LFS
history at `638b66b`; they are not duplicated in the active checkout.

## Imported files and placement

Source exports came from `outputs/isaac_sim_cap50000/` in the sibling
`drone-reconstruction` checkout. For each object, its `.usdz`, `_sim.usd` collision
stage and `.json` metadata were copied byte-for-byte. Rebuild inputs are the
corresponding `outputs/<name>_3dgut_mcmc_cap50000/ply/isolated.ply`, not the raw
50,000-point training clouds. Exact source paths, sizes and hashes are recorded in
[capped_objects_source.json](../../assets/splats/nighttime_net/capped_objects_source.json).
Generated local outputs are pinned by those hashes; the recorded source checkout
commit alone does not identify its untracked packaging scripts or output files.

`scripts/prepare_vla.sh` rebuilt the combined NuRec volume from the new PLYs and
updated its provenance and the bundle checksum manifest. Merely replacing the
standalone exports would not update the combined scene rendered by Isaac.

The scene JSON and gate YAML are unchanged. The dog remains at (1.35, 0, 0), yaw
0°, with maximum span 1.524 m; the dinosaur remains at (−1.35, 0, 0), yaw 180°,
with maximum span 1.0668 m. Normalization is recomputed from the new retained
centers, and each new collision proxy receives that same placement. The nighttime
background, net alignment, gate assets and gate poses are unchanged.

## Verification

**31 integration cases passed:** 25 CPU/OpenUSD cases, one full rebuild comparison
and five real Isaac/PhysX/GPU cases. Ruff formatting/checks and ty passed.

- Actual PLY header counts match source metadata and the combined provenance.
  Decoding both standalone NuRec payloads confirms their cleaned counts; decoding
  the active runtime confirms 1,093,001 centers. A fresh rebuild matches all six
  Gaussian attribute arrays within `atol=rtol=1e-6`.
- Relocated USD references resolve entirely inside the copied bundle. Object
  simulation stages reference their adjacent capped USDZs by relative filename.
- Isaac renders both objects, raycasts and physical drops hit their new collision
  proxies, and configured spans remain correct. Repeated flight, collision/disarm,
  reset and episode image/pose validation pass.
- Both stacked gates retain clearance with the new proxies. Normal and collision-
  guide rendering, all four actual-Archer opening passages, frame impacts and
  firmware-driven rail contact/reset tests pass.

The upstream count importer does not resolve NuRec field paths relative to nested
authoring layers, so the standalone count test reads each archive's nested
`0/gauss.usda` directly. The wrapper/dependencies are separately checked by OpenUSD.
The imported USDZs themselves are unchanged. Source metadata's historical
`render_validation: pending` is preserved; the Isaac results here document the
destination verification.

![Capped dog rendered in Isaac](evidence/capped_objects/dog.png)
![Capped dinosaur rendered in Isaac](evidence/capped_objects/dino.png)
![Both capped objects with projected collision proxies](evidence/capped_objects/both_colliders.png)

The snapshots show synthetic camera views, not an independent physical survey.
Existing approximate net alignment and human-transmitter acceptance limitations
remain. Test reports are committed in [evidence/capped_objects](evidence/capped_objects);
raw logs, recordings and stages are under `outputs/vla_validation/capped_objects/`.

The two-gate recording benchmark completed 65 powered simulation seconds across
33 short flights at **0.999× real time**, saving **1,004 frames with zero drops**.
All recordings validated and the session exited disarmed. On the RTX 4090 Laptop,
CPU PhysX p95 was 0.972 ms and GPU render p95 was 10.819 ms; peak simulator RSS was
5,445 MiB. These are current-run measurements, not an uninterrupted human-flight
acceptance result. Settings and timing details are in
[benchmark.json](evidence/capped_objects/benchmark.json).

## Git LFS

The existing `.gitattributes` covers `.usd`, `.usdz` and the input `.ply` files.
The seven replaced binary files are LFS objects: four standalone USD/USDZ exports,
two cleaned PLYs and the combined runtime USDZ. Metadata remains ordinary Git text.
The bundle manifest must be committed alongside all seven objects.

```bash
git lfs pull
uv run --no-project --python 3.11 python -m drone_vla.assets
```

The source reconstruction directory is not needed after checkout. Rebuilds use
the repository's cleaned inputs and locked export environment.

Remote verification passed after pushing asset commit `89e66a4`: a fresh shallow
clone with smudging disabled downloaded the entire splat bundle using `git lfs
pull --include='assets/splats/nighttime_net/**' --exclude=''`. No local LFS cache
was copied. All 14 files matched the checksum manifest, each of the seven new
payloads matched its committed LFS pointer's SHA-256 and size, cleaned PLY counts
matched the capped metadata, and all USD dependencies resolved inside the fresh
checkout. Exact object IDs and results are recorded in
[lfs.json](evidence/capped_objects/lfs.json).
