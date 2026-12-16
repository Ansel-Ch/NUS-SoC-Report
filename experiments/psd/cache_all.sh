#!/bin/bash
# Builds the provider cache for the final pool, using at most MAX_GPUS idle GPUs at once (shared box).
# Longest job first. Resumable: cache.py skips finished (domain, split) files.
# Launch detached: setsid nohup ~/fyp/psd/cache_all.sh > ~/fyp/cache_all.log 2>&1 < /dev/null &
set -o pipefail  # not -u: bash treats an empty associative array as unbound
source ~/fyp/env.sh
cd ~/fyp/psd
mkdir -p $FYP/cache/logs
MAX_GPUS=${MAX_GPUS:-2}

# Override with e.g. QUEUE_OVERRIDE="coder7b=Qwen/Qwen2.5-Coder-7B-Instruct qwen3b=Qwen/Qwen2.5-3B-Instruct"
QUEUE=("phi4 microsoft/phi-4" "qwen7b Qwen/Qwen2.5-7B-Instruct" "coder7b Qwen/Qwen2.5-Coder-7B-Instruct"
       "phi4mini microsoft/Phi-4-mini-instruct" "qwen3b Qwen/Qwen2.5-3B-Instruct")
if [ -n "${QUEUE_OVERRIDE:-}" ]; then QUEUE=(); for q in $QUEUE_OVERRIDE; do QUEUE+=("${q%%=*} ${q#*=}"); done; fi
declare -A GPU_OF   # pid -> gpu

reap() {
  for pid in "${!GPU_OF[@]}"; do
    if ! kill -0 $pid 2>/dev/null; then
      wait $pid; echo "   pid $pid (GPU ${GPU_OF[$pid]}) exited rc=$? $(date +%T)"; unset "GPU_OF[$pid]"
    fi
  done
}

for job in "${QUEUE[@]}"; do
  set -- $job
  while true; do
    reap
    if [ ${#GPU_OF[@]} -lt $MAX_GPUS ]; then
      claimed=" ${GPU_OF[*]:-} "
      gpu=""
      for g in $(~/fyp/freegpu.sh | tr , ' '); do [[ "$claimed" == *" $g "* ]] || { gpu=$g; break; }; done
      [ -n "$gpu" ] && break
    fi
    sleep 60
  done
  echo "== $1 on GPU $gpu $(date +%T)"
  CUDA_VISIBLE_DEVICES=$gpu python cache.py --model $2 --tag $1 > $FYP/cache/logs/$1.log 2>&1 &
  GPU_OF[$!]=$gpu
  sleep 180   # let vLLM allocate before freegpu.sh is consulted again
done
while [ ${#GPU_OF[@]} -gt 0 ]; do reap; sleep 60; done
echo "all done $(date +%T)"
