#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES=2
run_leads qwen3.5-4b w2v \
  --model Qwen/Qwen3.5-4B \
  --sglang-url http://127.0.0.1:30003 \
  --paradigm codeact --delineator neurokit \
  "$@"
