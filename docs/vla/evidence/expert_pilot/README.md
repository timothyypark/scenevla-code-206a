# Paired gate-to-landmark pilot

The pilot has eight instructions in the original simulator layout. Each asks the expert controller to pass forward through one of four openings, then approach and observe the dog or dinosaur. Three initial poses and two pace settings give 48 candidate flights. The protocol, CPU attempts, PhysX recordings and rendered visibility checks are stored in `outputs/synthetic/ben_gate_landmark_48_v2`.

## Design and split

The two pace conditions have identical starting poses and route parameters. The faster condition raises the reference travel speed by 15%. The controller's existing qualification limits apply to both. The planner uses gate-local crossing offsets and slopes from Ben's recordings, scaled to fit its existing full-body clearance margin. Its approach yaw rate uses achieved heading rates from samples where Ben held more than 5% yaw stick. The landmark viewing bearing comes from his last second approaching that object. This transfers measured features of the maneuvers. The synthetic controller generates its own commands, timing and braking.

The train and validation cases use different pilot recordings. The third recording of each of Ben’s eight instructions is reserved for comparison. Gate 1 upper → dinosaur is held out as a composition, uses independent starting poses, and uses a nominal template without copying a demonstration. The intended split is 28 train, 14 validation, and 6 compositional test flights. Dog/dinosaur counterfactuals on seen combinations share starts within their split. The original training catalog was checked for an equivalent held-out composition.

The initial preflight used a view selected from the gate exit heading. Keep its diagnostics under `outputs/synthetic/ben_gate_landmark_48`. The revised collection uses the expert object-relative viewing direction and retains every candidate's attempt log under `attempts/`. The semantic visibility pass renders object contributions; raw training frames contain the onboard camera only.

The instruction is identical within each pace pair. Baseline and faster are experimental conditions recorded in the design and episode metadata. Learning a user-selectable pace would require an explicit pace cue during training and inference. Ben's recordings also use a different camera mount. All pilot RGB is recorded with the synthetic inference camera at the achieved exposure pose.

## Reproduce

Use the corrected `batch_01_v1` Ben archive, the original local controller release and recordings, and the existing Isaac environment. The first command expects a fresh root. The CPU generator records nominal, heavier-offset and reduced-authority trials for each trajectory. The grouped batches give paired trajectories the same release split. Check available GPUs before starting the collection process.

```bash
dir=docs/vla/evidence/expert_pilot
root="$PWD/outputs/synthetic/ben_gate_landmark_48_v2"
expert=/path/to/batch_01_v1
scripts/run_vla_cpu.sh "$dir/collect.py" prepare --root "$root" --expert "$expert"
scripts/run_vla_cpu.sh "$dir/collect.py" generate --root "$root" --workers 6
scripts/run_vla_cpu.sh "$dir/collect.py" collect --root "$root"
scripts/run_vla_cpu.sh "$dir/audit.py" "$root" "$expert" "$root/audit"
```

Export the grouped batches with the existing waypoint and scene-waypoint exporters. The second export joins the three achieved future poses to each retained RGB exposure. Use the export environment from the training guide. [Release environment and verification](../../scene_waypoint_training.md)

```bash
export VLA_WAYPOINT_CAMPAIGN="$root"
export VLA_SCENE_SOURCE="$PWD/outputs/datasets/ben_gate_landmark_48_single"
export VLA_WAYPOINT_RELEASE="$PWD/outputs/datasets/ben_gate_landmark_48_scene"
uv run --no-project --python "$RELEASE_PYTHON" python -m drone_vla.waypoint_dataset \
  "$root" "$VLA_SCENE_SOURCE" --workers 4
PYTHONPATH="$PWD/../drone-vln/src" uv run --no-project --python "$RELEASE_PYTHON" \
  python -m drone_vla.scene_waypoint_dataset "$VLA_SCENE_SOURCE" "$root" "$VLA_WAYPOINT_RELEASE"
uv run --no-project --python "$RELEASE_PYTHON" python -m pytest -q tests/vla/test_scene_waypoint_release.py
```

For a pixel-level replay check, decode the RGB archives and compare each retained exposure with the model-sized image stored at the same simulation tick. The separate decoder audit fits percentiles on the original and pilot training splits combined and measures quantization error on each pilot split. Use the same release interpreter for both checks.

```bash
uv run --no-project --python "$RELEASE_PYTHON" python -m docs.vla.evidence.expert_pilot.verify_camera \
  "$root" "$VLA_WAYPOINT_RELEASE" "$root/audit/camera.json"
uv run --no-project --python "$RELEASE_PYTHON" python -m docs.vla.evidence.expert_pilot.check_tokens \
  outputs/datasets/controller_scene_waypoints_1000_v1 "$VLA_WAYPOINT_RELEASE" \
  outputs/models/vla_12_5/dataset_statistics.json "$root/audit"
scripts/run_vla_cpu.sh "$dir/review.py" "$root" "$VLA_WAYPOINT_RELEASE"
```

Open `review/index.html` in the campaign directory for the paired videos. The stills are sampled before the gate plane, after the full-body exit, and during the final landmark observation. The diagram beside each row uses the recorded vehicle positions.
