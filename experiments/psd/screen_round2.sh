#!/bin/bash
# Round-2 provider screen: cheap rungs (Qwen2.5-3B, Phi-4-mini) and a maths specialist (Qwen2.5-Math-7B).
# Hard domains only (math, kodcode, countdown) at 2,048 tokens, same protocol as the round-1 @hard passes.
# Launch detached: setsid nohup ~/fyp/psd/screen_round2.sh > ~/fyp/screen_round2.log 2>&1 < /dev/null &
set -uo pipefail
source ~/fyp/env.sh
cd ~/fyp/psd
mkdir -p $FYP/screen/logs

MODELS=("qwen3b Qwen/Qwen2.5-3B-Instruct" "phi4mini microsoft/Phi-4-mini-instruct" "math7b Qwen/Qwen2.5-Math-7B-Instruct")

for pair in "${MODELS[@]}"; do
  set -- $pair
  s=$(date +%s)
  hf download $2 --exclude "*.pth" --exclude "original/*" --exclude "*.gguf" --exclude "onnx/*" > /dev/null 2>> $FYP/logs/download.err
  echo "download $2 rc=$? $(( $(date +%s) - s ))s $(du -sh $HF_HOME/hub/models--${2/\//--} | cut -f1)"
done

for pair in "${MODELS[@]}"; do
  set -- $pair
  grep -q '"acc"' $FYP/screen/$1@hard.json 2>/dev/null && { echo "skip $1"; continue; }
  until gpu=$(~/fyp/freegpu.sh | cut -d, -f1); do echo "no free GPU, waiting"; sleep 120; done
  echo "== $1@hard on GPU $gpu $(date +%T)"
  CUDA_VISIBLE_DEVICES=$gpu timeout --signal=INT -k 60 45m python screen.py --model $2 --tag $1@hard \
    --domains math kodcode countdown --max_tokens 2048 > $FYP/screen/logs/$1@hard.log 2>&1
  echo "   rc=$? $(date +%T)"
done

python analyze_screen.py > $FYP/screen/ANALYSIS.md 2> $FYP/screen/logs/analyze.err
echo "all done $(date +%T)"
