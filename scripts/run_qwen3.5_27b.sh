#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES=4
run_leads qwen3.5-27b w2v \
  --model Qwen/Qwen3.5-27B \
  --sglang-url http://127.0.0.1:30005 \
  --paradigm codeact --delineator neurokit \
  "$@"
