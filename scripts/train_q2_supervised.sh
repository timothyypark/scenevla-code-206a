#!/usr/bin/env bash
# Run the Q2 course training to completion, surviving Isaac's crashes.
#
# Isaac Sim aborts spontaneously with
#
#   carb/Mutex.cpp(103): Mutex::lock(): Assertion (m_recursive) failed:
#   Recursion not allowed
#
# — a Carb tasking bug, not a configuration error: it took down the v12 run at
# iteration 193 with no Python traceback, no CUDA error, 134 GB of RAM free and
# the GPU at half load. (The v11 failure report saw the same assertion, but on
# shutdown after a SIGTERM, so it read as harmless. It is not.) Over a 30-hour
# run this will happen more than once.
#
# So supervise it: on any non-zero exit, find the highest-numbered checkpoint
# across every run directory of the experiment and resume from it, until the
# iteration target is met or the restart budget runs out. Losing up to
# SAVE_INTERVAL iterations per crash is the cost; losing the whole night is the
# alternative.
#
#   scripts/train_q2_supervised.sh                     # v13, resume-or-start, to 6000
#   TASK=Isaac-Drone-Racer-Q2-v12 EXPERIMENT=drone_racer_q2_v12 \
#     COLD_START=checkpoints/q2_v11_2550_rewarmed.pt scripts/train_q2_supervised.sh
#   TARGET_ITER=3000 scripts/train_q2_supervised.sh    # a shorter target
#   MAX_RESTARTS=0 scripts/train_q2_supervised.sh      # no supervision
set -uo pipefail

# REPO_DIR lets this run from a COPY of itself, which is not a nicety: bash
# reads a script by byte offset as it executes, so editing this file while a
# multi-hour supervision loop is running makes the loop resume into shifted
# text and build a command nobody wrote. (It did exactly that once, launching
# the -Play- task on 8192 environments.) Copy it aside, run the copy, and the
# original stays editable.
cd "${REPO_DIR:-$(dirname "$0")/..}"

TASK="${TASK:-Isaac-Drone-Racer-Q2-v13}"
EXPERIMENT="${EXPERIMENT:-drone_racer_q2_v13}"
TARGET_ITER="${TARGET_ITER:-6000}"
MAX_RESTARTS="${MAX_RESTARTS:-40}"
NUM_ENVS="${NUM_ENVS:-8192}"
# v13 changed the policy input from 33 dims to 39, so no earlier checkpoint
# can warm-start it. Empty means "start from scratch".
COLD_START="${COLD_START-}"
LOGDIR="logs/runlogs"
mkdir -p "$LOGDIR"

# Highest-iteration checkpoint from THIS supervision session only.
#
# Scanning the whole experiment directory was wrong and quietly so: several
# runs share one experiment name, so a fresh launch would "resume" from the
# highest-numbered checkpoint of some unrelated earlier run and silently ignore
# the COLD_START it was given. That happened — a run meant to start from an
# evaluated best-of-three checkpoint resumed from a stale model_150 instead.
#
# The rule now: crash-resume only ever picks up a run directory this supervisor
# created, so a restart continues THIS run and nothing else. Before the first
# attempt succeeds there is no such directory, so COLD_START is what is used.
SESSION_RUNS=()
latest_checkpoint() {
    local dir
    for dir in "${SESSION_RUNS[@]:-}"; do
        [[ -d "$dir" ]] || continue
        find "$dir" -name 'model_*.pt' 2>/dev/null
    done | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' | sort -rn | head -1 | cut -d' ' -f2-
}

# The run directory the trainer will create is timestamped at ITS startup, so
# record whatever appeared after this attempt began rather than guessing it.
record_session_run() {
    local newest
    newest="$(find "logs/rsl_rl/${EXPERIMENT}" -maxdepth 1 -mindepth 1 -type d -newermt "@$1" 2>/dev/null | sort | tail -1)"
    if [[ -n "$newest" ]] && [[ ! " ${SESSION_RUNS[*]:-} " == *" ${newest} "* ]]; then
        SESSION_RUNS+=("$newest")
        echo "[supervisor] this session's run directory: ${newest}"
    fi
}
latest_iter() {
    local ck="$1"
    [[ -z "$ck" ]] && echo 0 && return
    basename "$ck" | sed 's/model_\([0-9]*\)\.pt/\1/'
}

for (( attempt = 0; attempt <= MAX_RESTARTS; attempt++ )); do
    ck="$(latest_checkpoint)"
    it="$(latest_iter "$ck")"
    if [[ -z "$ck" ]]; then
        ck="$COLD_START"
        it=0
        echo "[supervisor] cold start${ck:+ from ${ck}}"
    else
        echo "[supervisor] resuming from ${ck} (iteration ${it})"
    fi

    remaining=$(( TARGET_ITER - it ))
    if (( remaining <= 0 )); then
        echo "[supervisor] target ${TARGET_ITER} reached at iteration ${it}. Done."
        exit 0
    fi

    log="${LOGDIR}/${EXPERIMENT}_$(date +%Y%m%d-%H%M%S).log"
    echo "[supervisor] attempt ${attempt}: ${remaining} iterations -> ${log}"
    started_at=$(date +%s)

    OMNI_KIT_ACCEPT_EULA=YES \
    PYTHONPATH=.:scripts \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    vendor/env_isaaclab5/bin/python -u drone_racer/rl/rsl_rl/train.py \
        --task "${TASK}" \
        --headless \
        --num_envs "${NUM_ENVS}" \
        --max_iterations "${remaining}" \
        ${ck:+--checkpoint "${ck}"} \
        ${EXTRA_ARGS:-} \
        > "${log}" 2>&1
    status=$?
    record_session_run "$started_at"

    if (( status == 0 )); then
        echo "[supervisor] training exited cleanly at $(date -Is)."
        exit 0
    fi

    reason="$(grep -a -m1 -oE 'Assertion .* failed[^\"]*|CUDA out of memory|Killed' "${log}" | head -1)"
    echo "[supervisor] exit ${status} at $(date -Is): ${reason:-no recognised cause; see ${log}}"
    # A crash inside the first few iterations is not a flake — it is a broken
    # configuration, and restarting into it forever helps nobody.
    new_it="$(latest_iter "$(latest_checkpoint)")"
    if (( new_it <= it )); then
        echo "[supervisor] no progress past iteration ${it} this attempt; stopping rather than looping."
        exit "${status}"
    fi
    sleep 20
done

echo "[supervisor] restart budget (${MAX_RESTARTS}) exhausted."
exit 1
