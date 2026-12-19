#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES=0
uv run python -m benchmarks.ecg_qa.run \
  --config benchmarks/ecg_qa/experiments/codeact.json \
  --ecg-dir "$ECG_DIR" \
  --provider sglang --model Qwen/Qwen3.8-27B \
  --sglang-url http://127.0.0.1:30001 \
  --delineator neurokit \
  --classifier w2v --classifier-checkpoint "$W2V_CHECKPOINT" \
  "$@"

uv run python -m benchmarks.ecg_qa.score \
  --config benchmarks/ecg_qa/experiments/codeact.json