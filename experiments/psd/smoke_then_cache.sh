#!/bin/bash
# Waits for the qwen7b cache job, runs short train.py smoke tests on the GPU it frees, then resumes
# the cache queue for the remaining models (always, even if a smoke test fails).
# Launch: setsid nohup ~/fyp/psd/smoke_then_cache.sh > ~/fyp/smoke.log 2>&1 < /dev/null &
set -o pipefail
source ~/fyp/env.sh
cd ~/fyp/psd
while pgrep -f "cache.py --model Qwen/Qwen2.5-7B-Instruct" > /dev/null; do sleep 20; done
echo "qwen7b cache finished $(date +%T)"; tail -8 $FYP/cache/logs/qwen7b.log | grep -E "acc|no-answer"
sleep 10
gpu=$(~/fyp/freegpu.sh | cut -d, -f1) || { echo "no free GPU for smoke tests"; gpu=""; }

if [ -n "$gpu" ]; then
  export CUDA_VISIBLE_DEVICES=$gpu
  rm -rf $FYP/runs/smoke_*
  S="--block 2 --eval_n 16 --final_eval_n 16 --budget 1e9"
  echo "== smoke_norm on GPU $gpu $(date +%T)"
  timeout 20m python train.py --run smoke_norm --providers qwen7b --selector headroom $S --max_rounds 4 \
    --checkpoints 0.5 > $FYP/runs_smoke_norm.log 2>&1; echo "   rc=$? $(date +%T)"
  echo "== smoke_branch $(date +%T)"
  timeout 15m python train.py --run smoke_branch --providers qwen7b --selector fixed --arm qwen7b:math $S \
    --max_rounds 2 --checkpoints --init_from $FYP/runs/smoke_norm/ckpt_050 > $FYP/runs_smoke_branch.log 2>&1
  echo "   rc=$? $(date +%T)"
  echo "== smoke_corr $(date +%T)"
  timeout 15m python train.py --run smoke_corr --reward corr --selector uniform $S --block 1 --max_rounds 3 \
    --checkpoints > $FYP/runs_smoke_corr.log 2>&1; echo "   rc=$? $(date +%T)"
  unset CUDA_VISIBLE_DEVICES
fi

echo "resuming cache queue $(date +%T)"
QUEUE_OVERRIDE="coder7b=Qwen/Qwen2.5-Coder-7B-Instruct phi4mini=microsoft/Phi-4-mini-instruct qwen3b=Qwen/Qwen2.5-3B-Instruct" \
  setsid nohup ~/fyp/psd/cache_all.sh > ~/fyp/cache_all2.log 2>&1 < /dev/null &
echo "done $(date +%T)"
