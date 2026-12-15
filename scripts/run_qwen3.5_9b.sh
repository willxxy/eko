#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES=3
run_leads qwen3.5-9b w2v \
  --model Qwen/Qwen3.5-9B \
  --sglang-url http://127.0.0.1:30004 \
  --paradigm codeact --delineator neurokit \
  "$@"
