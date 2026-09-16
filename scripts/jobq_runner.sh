#!/bin/bash
# ------------------------------------------------------------------------------
# jobq runner: ONE detached daemon on the box that runs queued GPU jobs one at a time.
#   * Jobs are bash files in $JQ/pending, run in name order (prefix them 010_, 020_, ...).
#   * Each job runs with a timeout (header line "# timeout: 4h", default 6h), output to
#     $LOGS/<job>.log. rc 0 -> done/, anything else (fail, timeout, kill) -> failed/, then the
#     runner moves on to the next job. A failure never stops the queue.
#   * An empty queue is not the end: the runner idles and starts new jobs as they are added,
#     so the GPU is never left idle between batches.
#   * One Isaac app at a time (club rule): before each job it waits until no process holds more
#     than 1 GB on the GPU, whoever owns it; after each job it kills this user's leftover Isaac
#     pythons.
#   * Survives the Mac sleeping, ssh dropping and this session ending: start it with
#     scripts/jobq start (setsid + nohup, no controlling terminal). flock stops a second runner.
#   * Controls: jobq pause (finish the current job, then wait), jobq resume, jobq stop (exit
#     after the current job). A job left in running/ by a dead runner is retried once.
# ------------------------------------------------------------------------------
set -u
JQ=${JQ:-/home/richik.pal/Desktop/Richik/jobq}
LOGS=/home/richik.pal/Desktop/Richik/logs/jobq
SUMMARY=/home/richik.pal/Desktop/Richik/logs/queue/summary.log
REPO=/home/richik.pal/Desktop/Richik/idr-ppo
mkdir -p $JQ/pending $JQ/running $JQ/done $JQ/failed $LOGS
exec 9>$JQ/runner.lock
flock -n 9 || { echo "[$(date -Is)] another jobq runner holds $JQ/runner.lock; exiting"; exit 0; }
echo $$ > $JQ/runner.pid
say () { echo "[$(date -Is)] $*" | tee -a $SUMMARY; }
gpu_busy () { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '$1 > 1000 {b=1} END {exit !b}'; }
reap_mine () { for pid in $(ps -u "$(id -un)" -o pid=,args= | awk '/env_isaaclab5\/bin\/pytho[n]/ {print $1}'); do kill -9 $pid 2>/dev/null; done; sleep 3; }

# recover a job a dead runner left behind: retry it once
for f in $JQ/running/*.sh; do
  [ -e "$f" ] || continue
  b=$(basename "$f")
  if [ -e "$JQ/running/$b.retried" ] || grep -q "^# jobq-retried" "$f"; then
    mv "$f" "$JQ/failed/$b"; say "JOBQ $b was interrupted twice; moved to failed/"
  else
    echo "# jobq-retried $(date -Is)" >> "$f"; mv "$f" "$JQ/pending/$b"; say "JOBQ $b was interrupted by a dead runner; requeued once"
  fi
done

say "JOBQ runner started (pid $$)"
idle_said=0
while true; do
  [ -e $JQ/STOP ] && { rm -f $JQ/STOP; say "JOBQ runner stopped on request"; exit 0; }
  if [ -e $JQ/PAUSE ]; then sleep 30; continue; fi
  next=$(ls $JQ/pending/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$next" ]; then
    [ $idle_said = 0 ] && { say "JOBQ queue empty; waiting for jobs"; idle_said=1; }
    sleep 60; continue
  fi
  idle_said=0
  waited=0
  while gpu_busy; do
    [ $waited = 0 ] && say "JOBQ GPU busy (another process holds >1 GB); waiting before $(basename $next)"
    waited=1; sleep 60
  done
  job=$(basename "$next" .sh)
  mv "$next" "$JQ/running/$job.sh"
  limit=$(grep -m1 -o '^# timeout: *[0-9]*[smhd]' "$JQ/running/$job.sh" | awk '{print $3}'); limit=${limit:-6h}
  say "JOBQ START $job (timeout $limit)"
  t0=$SECONDS
  ( cd $REPO && timeout -s KILL $limit bash -c "source scripts/jobq_lib.sh && source '$JQ/running/$job.sh'" ) > $LOGS/$job.log 2>&1 < /dev/null
  rc=$?
  mins=$(( (SECONDS - t0) / 60 ))
  if [ $rc -eq 0 ]; then
    mv "$JQ/running/$job.sh" "$JQ/done/$job.sh"; say "JOBQ OK $job ($mins min)"
  else
    why="rc=$rc"; [ $rc -eq 137 ] && why="killed or timed out after $limit"
    mv "$JQ/running/$job.sh" "$JQ/failed/$job.sh"; say "JOBQ FAIL $job ($why, $mins min) -- log $LOGS/$job.log; moving on"
  fi
  reap_mine
done
