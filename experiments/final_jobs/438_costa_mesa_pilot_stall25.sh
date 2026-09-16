# timeout: 3h
# The pilot on the Q3 course (Ben's Costa Mesa survey) with the stall window at 25 s. 437: exact 100% (256, 133 s), but
# under full noise 87.5% / 90.6% (seeds 9/21) and VisDR 96.9% - every loss a 'stall' at target 9 (G9 lower) 3 m short
# of the opening, 12.0 s after the upper pass: the eval's 12 s no-progress window is shorter than the upper -> around ->
# lower loop once the heading wait stretches it. Not a race rule. Same configuration otherwise, 32 drones per run.
export Q3_TRACK_YAML=aigp_costa_mesa_2lap.yaml AIGP_CAM_HFOV_DEG=75 AIGP_CAM_TILT_DEG=0 AIGP_SPAWN_PILLARS=1
unset Q3_RAIL_JSON
OUT=$L/pilot; mkdir -p $OUT
P=Isaac-Drone-Racer-Q3Phys-Comp-Play-v1
C=Isaac-Drone-Racer-Q3Phys-LiveComp-Play-v1
V=Isaac-Drone-Racer-Q3Phys-LiveCompVisDR-Play-v1
BASE="--episode_s 400 --stall_s 25 --ctrl_hz 50 --state_delay_ms 30 --turn_speed 0.5 --leg_alt_m 0 --gaze_m 15 --level_approach_m 3.0 --fix_radius_m 0"
GN="--live_fixes --live_detector gatenet --live_fix_quality --live_fix_gates 1 --live_fix_range_m 6 --fix_gain 0.5 --gatenet_thresh 0.6"
NOISE="--drift_model vio --vel_noise_mps 0.05 --vio_vel_tau_s 1.5 --pos_noise_m 0.45 --pos_noise_z_m 0.15 --noise_tau_s 1.5 --att_noise_deg 0.6 --att_noise_bound_deg 1.7 --gyro_noise_rps 0.05 --acc_noise_mps2 0.2 --rate_observer_tau_s 0.3"
GS25="--gate_speed 2.5 --cruise 2.8"
run () {  # tag task envs extra...
  local tag=$1 task=$2 envs=$3; shift 3
  timeout -s KILL 40m $PY -u scripts/eval_pilot.py --task $task --num_envs $envs --seed 9 --headless $BASE "$@" \
      --json_out $OUT/$tag.json --failure_map $OUT/$tag.map.json > $OUT/$tag.log 2>&1
  local rc=$?
  summary "  pilot $tag rc=$rc $(grep -ao '\[pilot\] completion.*' $OUT/$tag.log | tail -1 | cut -c1-110) | $(grep -ao '\[pilot\] live fixes {.*' $OUT/$tag.log | tail -1 | cut -c20-110) | $($PY scripts/summarize_failure_map.py $OUT/$tag.map.json 2>/dev/null | grep -ao 'by target.*' | cut -c1-120)"
  return $rc; }
G04="--fix_gain 0.4"
VP="--level_turn_m 3 --level_climb_k 1 --turn_out_m 3.5 --turn_z_frac 1.0 --yaw_wait 20,60,0.15"
GROW="--live_fix_ratio_grow 0.07"
FINAL="$GN $NOISE $G04 $VP $GROW"
FAILS () { python3 -c "
import json
d=json.load(open('$OUT/$1.map.json'))
print([(r['target'], r['cause']) for r in d['records'] if r['gates'] < d['num_gates']])"; }
fr () {  # tag task envs extra...
  local tag=$1; run "$@"; summary "    fails $tag: $(FAILS $tag) | $(grep -ao "assoc_widened.: [0-9]*" $OUT/$tag.log | tail -1)"; }
fr cms_vio_s9 $C 32 --enable_cameras $FINAL $GS25
fr cms_vio_s21 $C 32 --enable_cameras $FINAL $GS25 --seed 21
fr cms_visdr_s9 $V 32 --enable_cameras $FINAL $GS25
fr cms_visdr_s21 $V 32 --enable_cameras $FINAL $GS25 --seed 21
exit 0
