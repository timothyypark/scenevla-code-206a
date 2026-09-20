#!/usr/bin/env bash
# Run the learning-free pilot on the Costa Mesa course (double gate flown as a split-S) in Isaac Sim.
# See RUN_PILOT_COSTA_MESA.md at the repo root.
#
#   scripts/run_pilot_costa_mesa.sh MODE [N_DRONES] [SEED]
#
#   MODE  exact   perfect state, no camera                         (default 64 drones)
#         live    live GateNet fixes + VIO drift, plain scene      (default 32 drones)
#         visdr   live GateNet fixes + VIO drift + randomised textures and lighting (default 32 drones)
#         video   one visdr run recorded: chase view over the FPV frame, plus a 4x copy (2 drones)
#
# Output goes to $OUT (default logs/pilot_costa_mesa/): <mode>_s<seed>.json (completion, lap time, clearances),
# .map.json (where each drone ended) and .log; video mode writes pilot_costa_mesa_{raw,1x,4x}.mp4.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=${1:-}
SEED=${3:-9}
PY=${PY:-vendor/env_isaaclab5/bin/python}
OUT=${OUT:-logs/pilot_costa_mesa}
GATENET=${GATENET:-checkpoints/gatenet/gatenet_pilot.onnx}
mkdir -p "$OUT"

export Q3_TRACK_YAML=aigp_costa_mesa_2lap_splits.yaml   # the course, double gate as a split-S
export AIGP_CAM_HFOV_DEG=75                              # competition camera (VADR-TS-005): 75 deg HFOV
export AIGP_CAM_TILT_DEG=0
export AIGP_SPAWN_PILLARS=1                              # the six pillars from the contestant map
unset Q3_RAIL_JSON

[ -x "$PY" ] || { echo "no Isaac python at $PY - run ./setup.sh (or set PY=...)"; exit 1; }
if [ -z "${OMNI_KIT_ACCEPT_EULA:-}" ]; then
  echo "Isaac Sim needs its EULA accepted: export OMNI_KIT_ACCEPT_EULA=YES once you have read and accepted it."; exit 1
fi

# path, speed and heading loop (the validated configuration)
PATH_ARGS="--episode_s 400 --stall_s 25 --ctrl_hz 50 --state_delay_ms 30 --turn_speed 0.5 --leg_alt_m 0 --gaze_m 15
  --level_approach_m 3.0 --fix_radius_m 0 --gate_speed 2.5 --cruise 2.8
  --level_turn_m 3 --level_climb_k 1 --turn_out_m 3.5 --turn_z_frac 1.0 --yaw_wait 20,60,0.15"
# live gate fixes from GateNet
FIX_ARGS="--live_fixes --live_detector gatenet --gatenet_model $GATENET --gatenet_thresh 0.6 --live_fix_quality
  --live_fix_gates 1 --live_fix_range_m 6 --fix_gain 0.4 --live_fix_ratio_grow 0.07"
# state and sensor noise: VIO-style drift, attitude / gyro / accelerometer noise, 30 ms-old state
NOISE_ARGS="--drift_model vio --vel_noise_mps 0.05 --vio_vel_tau_s 1.5 --pos_noise_m 0.45 --pos_noise_z_m 0.15
  --noise_tau_s 1.5 --att_noise_deg 0.6 --att_noise_bound_deg 1.7 --gyro_noise_rps 0.05 --acc_noise_mps2 0.2
  --rate_observer_tau_s 0.3"

run () {  # tag task drones extra...
  local tag=$1 task=$2 n=$3; shift 3
  echo "== $tag: $task, $n drones, seed $SEED -> $OUT/$tag.log"
  $PY -u drone_racer/training/eval_pilot.py --task "$task" --num_envs "$n" --seed "$SEED" --headless $PATH_ARGS "$@" \
      --json_out "$OUT/$tag.json" --failure_map "$OUT/$tag.map.json" 2>&1 | tee "$OUT/$tag.log" | grep -a "^\[pilot\]" || true
  grep -a "\[pilot\] completion" "$OUT/$tag.log" | tail -1
}

need_gatenet () {
  [ -f "$GATENET" ] || { echo "GateNet weights missing at $GATENET (git lfs pull, or set GATENET=...)"; exit 1; }
}

case "$MODE" in
  exact)
    run "exact_s$SEED" Isaac-Drone-Racer-Q3Phys-Comp-Play-v1 "${2:-64}" ;;
  live)
    need_gatenet
    run "live_s$SEED" Isaac-Drone-Racer-Q3Phys-LiveComp-Play-v1 "${2:-32}" --enable_cameras $FIX_ARGS $NOISE_ARGS ;;
  visdr)
    need_gatenet
    run "visdr_s$SEED" Isaac-Drone-Racer-Q3Phys-LiveCompVisDR-Play-v1 "${2:-32}" --enable_cameras $FIX_ARGS $NOISE_ARGS ;;
  video)
    need_gatenet
    CAP="learning-free pilot, Costa Mesa, double gate as a split-S, 2 laps / 24 gates|state: VIO drift corrected only by live GateNet + PnP gate fixes|visual randomisation; camera 75 deg HFOV; gates at 2.5 m/s|green: GateNet detection used for a fix"
    run "video_s$SEED" Isaac-Drone-Racer-Q3Phys-LiveCompVisDR-Play-v1 "${2:-2}" --enable_cameras $FIX_ARGS $NOISE_ARGS \
        --video_out "$OUT/pilot_costa_mesa_raw.mp4" --video_chase --video_every 2 --video_env 0 --video_caption "$CAP"
    if command -v ffmpeg >/dev/null && [ -s "$OUT/pilot_costa_mesa_raw.mp4" ]; then
      FONT=$(fc-match -f "%{file}" "DejaVu Sans:bold" 2>/dev/null || true)
      ffmpeg -y -loglevel error -i "$OUT/pilot_costa_mesa_raw.mp4" -c:v libx264 -crf 23 -pix_fmt yuv420p \
          -movflags +faststart "$OUT/pilot_costa_mesa_1x.mp4"
      ffmpeg -y -loglevel error -i "$OUT/pilot_costa_mesa_raw.mp4" -an \
          -vf "setpts=PTS/4,drawtext=fontfile=$FONT:text='4x speed':x=w-tw-24:y=24:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10" \
          -c:v libx264 -crf 24 -pix_fmt yuv420p -movflags +faststart "$OUT/pilot_costa_mesa_4x.mp4"
      echo "video: $OUT/pilot_costa_mesa_1x.mp4 and $OUT/pilot_costa_mesa_4x.mp4 (env 0 is recorded)"
    fi ;;
  *)
    sed -n 2,14p "$0"; exit 1 ;;
esac
