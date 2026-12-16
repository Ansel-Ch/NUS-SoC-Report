#!/bin/bash
# Detached continuation of run_screen.sh: survives the Claude session / SSH disconnecting.
# Waits for the running driver (if any) to exit, runs whatever screens are still missing, re-scores
# any pass that was interrupted during scoring, then writes $FYP/screen/ANALYSIS.md.
# Launch: setsid nohup ~/fyp/psd/resume_screen.sh > ~/fyp/screen_resume.log 2>&1 < /dev/null &
set -uo pipefail
source ~/fyp/env.sh
cd ~/fyp/psd
mkdir -p $FYP/screen/logs

while pgrep -f "^/bin/bash /home/ansel/fyp/psd/run_screen.sh" > /dev/null; do sleep 60; done
echo "driver gone $(date +%T); resuming"

done_tag() { grep -q '"acc"' $FYP/screen/$1.json 2>/dev/null; }

screen() {  # tag model [extra args]
  local tag=$1 model=$2; shift 2
  done_tag $tag && { echo "skip $tag"; return; }
  if [ -f $FYP/screen/$tag.jsonl ] && grep -q '"gen_s"' $FYP/screen/$tag.json 2>/dev/null; then
    echo "rescore $tag (generation finished, scoring was interrupted)"
    python rescore.py $tag > $FYP/screen/logs/$tag.rescore.log 2>&1
    done_tag $tag && return
  fi
  local gpu
  until gpu=$(~/fyp/freegpu.sh | cut -d, -f1); do echo "no free GPU, waiting"; sleep 120; done
  echo "== $tag on GPU $gpu $(date +%T)"
  CUDA_VISIBLE_DEVICES=$gpu timeout --signal=INT -k 60 45m python screen.py --model $model --tag $tag "$@" \
    > $FYP/screen/logs/$tag.log 2>&1
  echo "   rc=$? $(date +%T)"
}

HARD="--domains math kodcode countdown"
screen student@hard     Qwen/Qwen2.5-1.5B-Instruct    $HARD --n 8 --temperature 1.0 --max_tokens 1024
for pair in "qwen7b Qwen/Qwen2.5-7B-Instruct" "qwen32b_awq Qwen/Qwen2.5-32B-Instruct-AWQ" \
            "qwen14b Qwen/Qwen2.5-14B-Instruct" "phi4 microsoft/phi-4" \
            "coder7b Qwen/Qwen2.5-Coder-7B-Instruct" "granite8b ibm-granite/granite-3.3-8b-instruct"; do
  set -- $pair
  screen $1      $2
  screen $1@hard $2 $HARD --max_tokens 2048
done

python analyze_screen.py > $FYP/screen/ANALYSIS.md 2> $FYP/screen/logs/analyze.err
echo "all done $(date +%T); analysis in $FYP/screen/ANALYSIS.md"
