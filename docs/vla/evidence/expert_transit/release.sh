#!/usr/bin/env bash
# Run from the simulation checkout. Set RELEASE_PYTHON to the TF 2.15 export interpreter.
set -euo pipefail
root=$(realpath "${1:?supply the campaign root}")
wave=${2:?supply 1 for the 64-flight set or 2 for the full 256-flight release}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/uv-cache}
export TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 OMP_NUM_THREADS=2 OPENCV_FFMPEG_THREADS=2
dir=docs/vla/evidence/expert_transit
export VLA_WAYPOINT_CAMPAIGN="$root"
count=256
if [[ "$wave" == 1 ]]; then
    count=64
    export VLA_WAYPOINT_CAMPAIGN="$root/first64"
    mkdir -p "$VLA_WAYPOINT_CAMPAIGN"
    for group in batch_000 batch_010 batch_020 batch_030 batch_040 batch_050 batch_060 batch_073; do
        if [[ ! -e "$VLA_WAYPOINT_CAMPAIGN/$group" ]]; then
            ln -s "$root/$group" "$VLA_WAYPOINT_CAMPAIGN/$group"
        fi
    done
else
    [[ "$wave" == 2 ]]
fi
export VLA_SCENE_SOURCE="$PWD/outputs/datasets/ben_continuous_${count}_single"
export VLA_WAYPOINT_RELEASE="$PWD/outputs/datasets/ben_continuous_${count}_scene"
py=(uv run --no-project --python "${RELEASE_PYTHON:?set RELEASE_PYTHON}" python)
"${py[@]}" -c 'import json,sys; from pathlib import Path; rows=[json.loads(p.read_text()) for p in Path(sys.argv[1]).glob("batch_*/collection_complete.json")]; assert sum(r["qualified"] for r in rows)==int(sys.argv[2])' "$VLA_WAYPOINT_CAMPAIGN" "$count"
if [[ ! -f "$VLA_SCENE_SOURCE/release.json" ]]; then
    "${py[@]}" -m drone_vla.waypoint_dataset "$VLA_WAYPOINT_CAMPAIGN" "$VLA_SCENE_SOURCE" --workers 3
fi
if [[ ! -f "$VLA_WAYPOINT_RELEASE/release.json" ]]; then
    PYTHONPATH="${DRONE_VLN_SRC:-$PWD/../drone-vln/src}" "${py[@]}" -m drone_vla.scene_waypoint_dataset "$VLA_SCENE_SOURCE" "$VLA_WAYPOINT_CAMPAIGN" "$VLA_WAYPOINT_RELEASE"
fi
audit="$root/evaluation/wave$wave-recorded"
"${py[@]}" -m pytest -q tests/vla/test_scene_waypoint_release.py
VLA_WAYPOINT_RELEASE="$VLA_SCENE_SOURCE" "${py[@]}" -m pytest -q tests/vla/test_waypoint_release.py::test_recorded_waypoints_match_rlds
"${py[@]}" -m docs.vla.evidence.expert_pilot.verify_camera "$VLA_WAYPOINT_CAMPAIGN" "$VLA_WAYPOINT_RELEASE" "$audit/camera.json"
if [[ "$wave" == 2 ]]; then
    "${py[@]}" -m docs.vla.evidence.expert_pilot.check_tokens outputs/datasets/controller_scene_waypoints_1000_v1 "$VLA_WAYPOINT_RELEASE" outputs/models/vla_12_5/dataset_statistics.json "$audit"
fi
"${py[@]}" "$dir/read_dataset.py" "$VLA_WAYPOINT_RELEASE" > "$audit/reader-example.json"
