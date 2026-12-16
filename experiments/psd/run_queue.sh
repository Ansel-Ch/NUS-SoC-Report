#!/bin/bash
# Runs a queue of jobs on idle GPUs, at most MAX_GPUS at a time (shared machine).
# Queue file: one job per line, "<run_name> <command...>", run from this folder; '#' lines are ignored.
# A job is done when $FYP/runs/<run_name>/summary.json exists (train.py writes it; SFT jobs end with
# `evaluate_adapter.py --out $FYP/runs/<run_name>/summary`); done jobs are skipped.
# Launch detached: setsid nohup experiments/psd/run_queue.sh jobs.txt > ~/fyp/queue.log 2>&1 < /dev/null &
set -o pipefail
source ~/fyp/env.sh
QUEUE_FILE=$(realpath "$1")
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
MAX_GPUS=${MAX_GPUS:-2}
mkdir -p $FYP/runs/logs
declare -A GPU_OF

reap() {
  for pid in "${!GPU_OF[@]}"; do
    if ! kill -0 $pid 2>/dev/null; then
      wait $pid; echo "   pid $pid (GPU ${GPU_OF[$pid]}) rc=$? $(date +%T)"; unset "GPU_OF[$pid]"
    fi
  done
}

while read -r name cmd; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  [ -f $FYP/runs/$name/summary.json ] && { echo "skip $name"; continue; }
  while true; do
    reap
    if [ ${#GPU_OF[@]} -lt $MAX_GPUS ]; then
      claimed=" ${GPU_OF[*]:-} "
      gpu=""
      for g in $("$HERE/freegpu.sh" | tr , ' '); do [[ "$claimed" == *" $g "* ]] || { gpu=$g; break; }; done
      [ -n "$gpu" ] && break
    fi
    sleep 60
  done
  if [ -d $FYP/runs/$name ] && [ ! -f $FYP/runs/$name/summary.json ]; then
    mv $FYP/runs/$name $FYP/runs/$name.incomplete.$(date +%s)   # a crashed attempt; keep for inspection
  fi
  echo "== $name on GPU $gpu $(date +%T)"
  CUDA_VISIBLE_DEVICES=$gpu bash -c "$cmd" > $FYP/runs/logs/$name.log 2>&1 < /dev/null &
  GPU_OF[$!]=$gpu
  sleep 150   # let the job allocate GPU memory before freegpu.sh is consulted again
done < "$QUEUE_FILE"
while [ ${#GPU_OF[@]} -gt 0 ]; do reap; sleep 60; done
echo "queue done $(date +%T)"
