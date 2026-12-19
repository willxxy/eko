#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES=0
run_leads qwen3.8-27b w2v \
  --sglang-url http://127.0.0.1:30001 \
  --paradigm codeact --delineator neurokit \
  "$@"
