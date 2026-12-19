#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES=1
run_leads qwen3-32b w2v \
  --model Qwen/Qwen3-32B \
  --sglang-url http://127.0.0.1:30002 \
  --paradigm codeact --delineator neurokit \
  "$@"
