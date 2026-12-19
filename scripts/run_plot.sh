#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES=3
run_leads qwen3.8-27b-neurokit-w2v-image w2v \
  --sglang-url http://127.0.0.1:30004 \
  --paradigm codeact --delineator neurokit --ecg-image \
  "$@"
