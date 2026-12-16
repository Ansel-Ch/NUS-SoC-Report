#!/bin/bash
# Screens the student and every candidate provider, one model at a time on one free GPU.
# Models not yet downloaded are waited for (the download log must show "<model> rc=0").
set -uo pipefail
source ~/fyp/env.sh
cd ~/fyp/psd
mkdir -p $FYP/screen/logs
DL_LOG=${DL_LOG:-/dev/null}

screen() {  # tag model [extra args]
  local tag=$1 model=$2; shift 2
  [ -f $FYP/screen/$tag.json ] && { echo "skip $tag"; return; }
  if grep -q "$model" <<<"$WAIT_FOR" && ! grep -q "^$model rc=0" $DL_LOG; then
    echo "waiting for $model download"
    until grep -q "^$model rc=0" $DL_LOG; do sleep 30; done
  fi
  local gpu
  until gpu=$(~/fyp/freegpu.sh | cut -d, -f1); do echo "no free GPU, waiting"; sleep 60; done
  echo "== $tag on GPU $gpu $(date +%T)"
  CUDA_VISIBLE_DEVICES=$gpu timeout --signal=INT -k 60 45m python screen.py --model $model --tag $tag "$@" \
    > $FYP/screen/logs/$tag.log 2>&1
  echo "   rc=$? $(date +%T)"
}

WAIT_FOR="microsoft/phi-4 Qwen/Qwen2.5-Coder-7B-Instruct ibm-granite/granite-3.3-8b-instruct"
HARD="--domains math kodcode countdown"
# Base pass (countdown, gsm8k, mbpp at 1,024 tokens) was done for the first four; add the hard pass.
screen student@hard     Qwen/Qwen2.5-1.5B-Instruct    $HARD --n 8 --temperature 1.0 --max_tokens 1024
screen qwen7b@hard      Qwen/Qwen2.5-7B-Instruct      $HARD --max_tokens 2048
screen qwen32b_awq@hard Qwen/Qwen2.5-32B-Instruct-AWQ $HARD --max_tokens 2048
screen qwen14b@hard     Qwen/Qwen2.5-14B-Instruct     $HARD --max_tokens 2048
for pair in "phi4 microsoft/phi-4" "coder7b Qwen/Qwen2.5-Coder-7B-Instruct" "granite8b ibm-granite/granite-3.3-8b-instruct"; do
  set -- $pair
  screen $1      $2
  screen $1@hard $2 $HARD --max_tokens 2048
done
echo "all done $(date +%T)"
