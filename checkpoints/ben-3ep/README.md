# Ben-3ep OpenVLA-Mini checkpoint

The three Git LFS parts contain the full step-002208 state dictionary, including both vision encoders, the projector and the language model. This preserves the exact weights supplied in `drone-scene-ft-ben-3ep.zip`. The configuration uses the registered base architecture. The action normalization belongs to this checkpoint.

Restore the inference directory from the repository root. These commands verify the assembled model and both JSON files before use.

```bash
git lfs pull --include='checkpoints/ben-3ep/weights.gz.part-*'
model=outputs/models/drone-scene-ft-ben-3ep
mkdir -p "$model/checkpoints"
cp checkpoints/ben-3ep/{config.json,dataset_statistics.json} "$model/"
cat checkpoints/ben-3ep/weights.gz.part-* | gzip -dc > "$model/checkpoints/step-002208.pt"
(cd "$model" && sha256sum -c ../../../checkpoints/ben-3ep/SHA256SUMS)
```

See the [paired flight evaluation and videos](../../docs/vla/evidence/ben_checkpoint_comparison/README.md).
