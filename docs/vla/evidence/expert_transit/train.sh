#!/usr/bin/env bash
# Start a fresh optimizer from the supplied native 12-waypoint checkpoint.
set -euo pipefail
release=$(realpath "${1:?supply the extracted or combined scene release root}")
checkpoint=$(realpath "${2:?supply the checkpoint .pt inside its checkpoints directory}")
steps=${3:-2}
run_id=${4:-transit-smoke}
: "${OPENVLA_PYTHON:?set the training interpreter}"
: "${OPENVLA_FORK:?set the path to the scene-conditioned OpenVLA fork}"
: "${VLA_RUNS_DIR:?set a writable output directory}"
: "${HF_TOKEN:?set the Hugging Face access token in the environment}"
export VLA_WAYPOINT_RELEASE="$release"
test -f "$release/scene_graph.json"
test -f "$release/release.json"
test -f "$checkpoint"
test -f "$(dirname "$checkpoint")/../dataset_statistics.json"
export PRISMATIC_DATA_ROOT
PRISMATIC_DATA_ROOT=$(dirname "$release")
cd "$OPENVLA_FORK"
ngpu=${GPUS:-2}
batch=${PER_DEVICE_BATCH:-8}
uv run --no-project --python "$OPENVLA_PYTHON" python -m torch.distributed.run \
  --standalone --nnodes 1 --nproc-per-node "$ngpu" vla-scripts/train.py \
  --vla.type prism-qwen25-dinosiglip-224px+0_5b+mx-drone-scene-waypoint \
  --pretrained_checkpoint "$checkpoint" --is_resume False --hf_token HF_TOKEN \
  --data_root_dir "$release" --vla.expected_world_size "$ngpu" \
  --vla.per_device_batch_size "$batch" --vla.global_batch_size "$((batch*ngpu))" \
  --vla.max_steps "$steps" --run_root_dir "$VLA_RUNS_DIR" --run_id "$run_id" --trackers '["jsonl"]'
