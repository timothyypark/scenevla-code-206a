#!/bin/bash
# Shared helpers and names for jobq jobs (scripts/jobq_runner.sh sources this before each job).
# Jobs run from the repo root. The runner owns queueing, timeouts, GPU waiting and reaping;
# a job only has to exit non-zero when it failed.
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=.:scripts CUDA_VISIBLE_DEVICES=0
PY=vendor/env_isaaclab5/bin/python
L=/home/richik.pal/Desktop/Richik/logs; Q=$L/queue; mkdir -p $Q
T=/home/richik.pal/Desktop/Richik/idr-ppo/drone_racer/tracks
G=env.observations.policy.gate_uv.params
N=env.observations.policy.next_gate_uv.params
ALG="agent.algorithm.learning_rate=3.0e-4 agent.algorithm.schedule=adaptive agent.algorithm.desired_kl=0.008 agent.algorithm.clip_param=0.15 agent.algorithm.entropy_coef=0.0"
# physical course (v7) resources
TRACK=aigp_physical_2lap.yaml
FULL=$T/aigp_physical_rail.json
FULL_CAP6=$T/aigp_physical_rail_cap6.json
TURN=$T/aigp_physical_rail_turn.json
TURN_CAP6=$T/aigp_physical_rail_turn_cap6.json
# reward / observation override bundles
RW="env.rewards.crash.weight=-15.0"
ANG="$G.angular_fallback_blend=1.0 $N.angular_fallback_blend=1.0"
cap () { echo "env.rewards.speed_cap.weight=-0.5 env.rewards.speed_cap.params.cap_mps=$1"; }
YAW="env.rewards.heading_target.weight=1.0 $ANG $(cap 8.0)"
# checkpoints
M4=checkpoints/local/model_3645_4x512.pt
M4S=checkpoints/local/model_3645_4x512_std0.08.pt
M4S20=checkpoints/local/model_3645_4x512_std0.20.pt
H7=checkpoints/local/h7_official_last.pt
CAP8=checkpoints/local/phys_cap8_last.pt
P11=checkpoints/local/p11_full_last.pt

summary () { echo "[$(date -Is)] $*" | tee -a $Q/summary.log; }
need () { for f in "$@"; do [ -f "$f" ] || { summary "  missing input $f"; return 1; }; done; }
last_ckpt () { local d; d=$(ls -td logs/rsl_rl/*/*_$1 2>/dev/null | head -1); ls $d/model_*.pt 2>/dev/null | sort -V | tail -1; }
gates_tail () { grep -o 'gates_passed: [0-9.]*' $1 | tail -50 | awk -F': ' '{s+=$2; n++} END {if (n) printf "%.3f", s/n; else print 0}'; }
metric_tail () { grep -o "$2: [0-9.]*" $1 | tail -20 | awk -F': ' '{s+=$2; n++} END {if (n) printf "%.4f", s/n; else print 0}'; }
pad_gates () { python3 -c "import json;print(json.load(open('$L/$1.json'))['mean_gates'])" 2>/dev/null || echo -1; }
train_summary () {  # tag rc
  summary "  train $1 rc=$2 gates(last50)=$(gates_tail $Q/$1.train.log) S0=$(metric_tail $Q/$1.train.log gate_03_passed) G0up=$(metric_tail $Q/$1.train.log gate_04_passed) G1=$(metric_tail $Q/$1.train.log gate_05_passed) len=$(metric_tail $Q/$1.train.log 'Mean episode length')"; }
ev () {  # out task ckpt extra...   HEADLESS=1: analytic corners, 512 envs; else live cameras, 128 envs
  local out=$1 task=$2 ckpt=$3; shift 3
  local cam="--enable_cameras --num_envs 128"; [ "${HEADLESS:-0}" = 1 ] && cam="--num_envs 512"
  timeout -s KILL 30m $PY -u scripts/eval_pad_start.py --task $task --checkpoint $ckpt $cam --seed 1 --headless --json_out $L/$out.json --trajectory_out $L/$out.traj.npz "$@" > $L/$out.log 2>&1
  local rc=$?
  summary "  eval $out rc=$rc $(grep -o 'PADEVAL_JSON.*' $L/$out.log | grep -o '"mean_gates[^}]*frac_complete": [0-9.]*\|"best_lap_s": [0-9.]*, "mean_lap_s": [0-9.]*' | tr '\n' ' ')"
  return $rc; }
train () {  # tag task ckpt seed iters cap overrides...
  local tag=$1 task=$2 ckpt=$3 seed=$4 iters=$5 limit=$6; shift 6
  local ck=""; [ "$ckpt" != "none" ] && ck="--checkpoint $ckpt --weights-only"
  timeout -s KILL $limit $PY -u drone_racer/rl/rsl_rl/train.py --task $task $ck --run_name $tag --headless --seed $seed --max_iterations $iters "$@" > $Q/$tag.train.log 2>&1
  local rc=$?; local last; last=$(last_ckpt $tag); [ -n "$last" ] && cp "$last" checkpoints/local/${tag}_last.pt
  train_summary $tag $rc
  [ -n "$last" ]; }

# ---- completion campaign (Sep 13): finish both laps of the physical course, however slowly --------------
# 90 s episodes (two laps at 6 m/s would overrun 45 s), global cap 6 m/s, 4 m/s within 4 m of G0 (lap-2 entry).
ZONE="env.rewards.speed_cap_g0.weight=-0.5 env.rewards.speed_cap_g0.params.cap_mps=4.0 env.rewards.speed_cap_g0.params.radius_m=4.0"
[ -f $L/done_smoke_zone.ok ] || ZONE=""      # 095_done_smoke proves the zone limit runs; without it, leave it out
DONE_BASE="$ANG $(cap 6.0) $ZONE env.episode_length_s=90.0"
DONE_H1="$DONE_BASE env.rewards.heading_target.weight=1.0"
DONE_H3="$DONE_BASE env.rewards.heading_target.weight=3.0"
EV90="$ANG env.episode_length_s=90.0"
# score a finished run by its pad-start eval on v7: two-lap completion first, then mean gates
done_score () {
  local t=$1 j=$L/${1}_headless.json
  [ "$t" = fake_v8b ] && j=$L/fake_v8b_headless_v7.json
  [ -f "$j" ] && [ -f checkpoints/local/${t}_last.pt ] || { echo -1; return; }
  python3 -c "import json;d=json.load(open('$j'));print(1000*d['frac_complete']+d['mean_gates'])" 2>/dev/null || echo -1; }
best_done () {  # best_done tag...  -> prints the best tag (empty if none)
  local best="" bs=-1 s t
  for t in "$@"; do s=$(done_score $t); if awk "BEGIN{exit !($s > $bs)}"; then bs=$s; best=$t; fi; done
  [ -n "$best" ] && summary "  best_done among [$*]: $best (score $bs = 1000*completion + gates)"
  echo "$best"; }

# ---- one robust finisher (Sep 13 19:30): pick and train by completion UNDER randomisation + sensor noise ----------
rob_score () {  # tag -> 1000 x completion + mean gates in its Robust-Play --noise eval (-1 if none)
  local j=$L/${1}_robusteval.json
  [ -f "$j" ] && [ -f checkpoints/local/${1}_last.pt ] || { echo -1; return; }
  python3 -c "import json;d=json.load(open('$j'));print(1000*d['frac_complete']+d['mean_gates'])" 2>/dev/null || echo -1; }
best_robust () {  # tag... -> best tag by rob_score
  local best="" bs=-1 s t
  for t in "$@"; do s=$(rob_score $t); if awk "BEGIN{exit !($s > $bs)}"; then bs=$s; best=$t; fi; done
  [ -n "$best" ] && summary "  best_robust among [$*]: $best (score $bs = 1000*completion + gates, randomised + noisy)"
  echo "$best"; }
robust_eval () {  # tag [plant: 85c|comp] -> writes ${tag}_robusteval.json (90 s, randomisation, sensor noise, failure map)
  local t=$1 task=Isaac-Drone-Racer-Q3Phys-Robust-Play-v1
  [ "${2:-85c}" = comp ] && task=Isaac-Drone-Racer-Q3Phys-CompRobust-Play-v1
  HEADLESS=1 ev ${t}_robusteval $task checkpoints/local/${t}_last.pt $EV90 --noise --failure_map $L/${t}_robusteval.map.json; }
