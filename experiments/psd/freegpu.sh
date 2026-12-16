#!/bin/bash
# Prints the indices of GPUs using < ${1:-1000} MiB and < 5% util (comma-separated), or exits 1 if none.
# Usage: export CUDA_VISIBLE_DEVICES=$(~/fyp/freegpu.sh) || { echo "no free GPU"; exit 1; }
ids=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
      awk -F', ' -v m=${1:-1000} '$2 < m && $3 < 5 {print $1}' | paste -sd,)
[ -n "$ids" ] && echo "$ids" || exit 1
