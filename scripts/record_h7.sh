#!/bin/bash
# Record H7 (competition plant, OFFICIAL livery, live YOLO26 + deploy association, exact ego),
# all 8 envs, so a completing lap can be picked. The queue-4 runner is paused (SIGSTOP)
# while this runs; it is resumed by the caller afterwards.
set -u
cd ~/Desktop/Richik/idr-ppo
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=.:scripts CUDA_VISIBLE_DEVICES=0
L=/home/richik.pal/Desktop/Richik/logs
echo "[$(date -Is)] RECORD H7 official livery, 8 envs"
timeout -s KILL 20m vendor/env_isaaclab5/bin/python -u scripts/eval_pad_start.py --task Isaac-Drone-Racer-Q2-LiveCompOfficial-Play-v1 \
  --checkpoint checkpoints/local/h7_official_last.pt --num_envs 8 --seed 1 --headless --enable_cameras \
  --video_out $L/lap_H7_official.mp4 --video_env 0,1,2,3,4,5,6,7 --json_out $L/lap_H7_official_run.json \
  env.observations.policy.gate_uv.params.vio_vel_sigma_mps=0.0 > $L/lap_H7_official.log 2>&1
echo "[$(date -Is)] record exit $?"
grep "\[VIDEO\]" $L/lap_H7_official.log
echo "[$(date -Is)] RECORD DONE"
