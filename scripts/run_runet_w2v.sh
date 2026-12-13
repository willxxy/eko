#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES=2
run_leads qwen3.8-27b-runet-w2v w2v \
  --sglang-url http://127.0.0.1:30003 \
  --paradigm codeact --delineator runet --delineator-checkpoint "$RUNET_CHECKPOINT" \
  "$@"
