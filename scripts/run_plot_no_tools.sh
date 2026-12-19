#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES=7
run_leads qwen3.8-27b-image none \
  --sglang-url http://127.0.0.1:30008 \
  --paradigm codeact --ecg-image \
  "$@"
