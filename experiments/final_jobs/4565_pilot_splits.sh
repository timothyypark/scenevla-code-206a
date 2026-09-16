# timeout: 3h
# SPLIT-S DOUBLE GATE (Richik, 2026-09-18): the upper opening is flown from G8's side heading south, the drone swoops
# down under it and comes back north through the lower opening - one motion, opposite directions. The survey build had
# both openings in the same direction, so every pilot and PPO run circled each opening. Course
# aigp_costa_mesa_2lap_splits.yaml = the 2-lap course with G9-upper's yaw flipped. Pilot: exact state (64), live GateNet
# + VIO + visual randomisation (32, seeds 9/21), then the video (1x + 4x).
export Q3_TRACK_YAML=aigp_costa_mesa_2lap_splits.yaml AIGP_CAM_HFOV_DEG=75 AIGP_CAM_TILT_DEG=0 AIGP_SPAWN_PILLARS=1
unset Q3_RAIL_JSON
OUT=$L/video; mkdir -p $OUT $L/pilot
V=Isaac-Drone-Racer-Q3Phys-LiveCompVisDR-Play-v1
BASE="--episode_s 400 --stall_s 25 --ctrl_hz 50 --state_delay_ms 30 --turn_speed 0.5 --leg_alt_m 0 --gaze_m 15 --level_approach_m 3.0 --fix_radius_m 0"
GN="--live_fixes --live_detector gatenet --live_fix_quality --live_fix_gates 1 --live_fix_range_m 6 --fix_gain 0.5 --gatenet_thresh 0.6"
NOISE="--drift_model vio --vel_noise_mps 0.05 --vio_vel_tau_s 1.5 --pos_noise_m 0.45 --pos_noise_z_m 0.15 --noise_tau_s 1.5 --att_noise_deg 0.6 --att_noise_bound_deg 1.7 --gyro_noise_rps 0.05 --acc_noise_mps2 0.2 --rate_observer_tau_s 0.3"
FINAL="$GN $NOISE --fix_gain 0.4 --level_turn_m 3 --level_climb_k 1 --turn_out_m 3.5 --turn_z_frac 1.0 --yaw_wait 20,60,0.15 --live_fix_ratio_grow 0.07 --gate_speed 2.5 --cruise 2.8"
CAP="learning-free pilot on Costa Mesa, double gate as a split-S, 2 laps / 24 gates, competition plant, 50 Hz control on 30 ms-old state|state: VIO drift (0.05 m/s velocity, 0.45 m position), corrected only by live GateNet + PnP gate fixes|visual randomisation: textures + lighting; camera 75 deg HFOV, 0 deg tilt; gates at 2.5 m/s|green: GateNet detection used for a fix"
PE=Isaac-Drone-Racer-Q3Phys-Comp-Play-v1
prun () {  # tag task envs seed extra...
  local tag=$1 task=$2 envs=$3 seed=$4; shift 4
  timeout -s KILL 40m $PY -u scripts/eval_pilot.py --task $task --num_envs $envs --seed $seed --headless $BASE "$@" \
      --json_out $L/pilot/$tag.json --failure_map $L/pilot/$tag.map.json > $L/pilot/$tag.log 2>&1
  summary "  pilot $tag rc=$? $(grep -ao '\[pilot\] completion.*' $L/pilot/$tag.log | tail -1 | cut -c1-120)"; }
prun splits_exact $PE 64 9 --level_turn_m 3 --level_climb_k 1 --turn_out_m 3.5 --turn_z_frac 1.0 --yaw_wait 20,60,0.15 --gate_speed 2.5 --cruise 2.8
prun splits_visdr_s9 $V 32 9 --enable_cameras $FINAL
prun splits_visdr_s21 $V 32 21 --enable_cameras $FINAL
tag=pilot_splits_visdr
timeout -s KILL 40m $PY -u scripts/eval_pilot.py --task $V --enable_cameras --num_envs 2 --seed 9 --headless $BASE $FINAL \
    --video_out $OUT/${tag}_raw.mp4 --video_chase --video_every 2 --video_env 0 --video_caption "$CAP" \
    --json_out $L/pilot/video_$tag.json > $L/pilot/video_$tag.log 2>&1
summary "  video $tag rc=$? $(grep -ao '\[pilot\] completion.*' $L/pilot/video_$tag.log | tail -1 | cut -c1-120)"
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf; [ -f $FONT ] || FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
if [ -s $OUT/${tag}_raw.mp4 ]; then
  ffmpeg -y -loglevel error -i $OUT/${tag}_raw.mp4 -c:v libx264 -crf 23 -preset medium -pix_fmt yuv420p -movflags +faststart $OUT/${tag}_1x.mp4
  ffmpeg -y -loglevel error -i $OUT/${tag}_raw.mp4 -an -vf "setpts=PTS/4,drawtext=fontfile=$FONT:text='4x speed':x=w-tw-24:y=24:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10" \
      -c:v libx264 -crf 24 -preset medium -pix_fmt yuv420p -movflags +faststart $OUT/${tag}_4x.mp4
  summary "  video $tag encoded: $(ls -la $OUT/${tag}_1x.mp4 $OUT/${tag}_4x.mp4 | awk '{print $5, $9}' | tr '\n' ' ')"
fi
exit 0
