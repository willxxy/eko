#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
CONFIG="${CONFIG:-benchmarks/marquette_12sl/experiments/codeact_rules_only.json}"
SGLANG_URL="${SGLANG_URL:-http://127.0.0.1:30001}"
MODEL="${MODEL:-Qwen/Qwen3.8-27B}"

uv run python -m benchmarks.marquette_12sl.run \
  --config "$CONFIG" \
  --provider sglang --model "$MODEL" \
  --sglang-url "$SGLANG_URL" \
  --delineator-checkpoint "$RUNET_CHECKPOINT" \
  --classifier-checkpoint "$W2V_CHECKPOINT" \
  "$@"

uv run python -m benchmarks.marquette_12sl.score \
  --config "$CONFIG"
