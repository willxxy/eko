#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES=6
run_leads qwen3.8-27b-neurokit-ecgfounder ecg_founder \
  --sglang-url http://127.0.0.1:30007 \
  --paradigm codeact --delineator neurokit \
  "$@"
