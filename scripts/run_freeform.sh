#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES=5
run_leads qwen3.8-27b-free none \
  --sglang-url http://127.0.0.1:30006 \
  --paradigm freeform \
  "$@"
