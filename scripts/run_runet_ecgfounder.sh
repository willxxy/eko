#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES=1
run_leads qwen3.8-27b-runet-ecgfounder ecg_founder \
  --sglang-url http://127.0.0.1:30002 \
  --paradigm codeact --delineator runet --delineator-checkpoint "$RUNET_CHECKPOINT" \
  "$@"
