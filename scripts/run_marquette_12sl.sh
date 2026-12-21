#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
CONFIG="${CONFIG:-benchmarks/marquette_12sl/experiments/codeact_rules_only.json}"
SGLANG_URL="${SGLANG_URL:-http://127.0.0.1:30003}"
MODEL="${MODEL:-Qwen/Qwen3.8-27B}"

score_args=(--config "$CONFIG")
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in
    --output)
      if (( i + 1 < ${#args[@]} )); then
        out="${args[i + 1]}"
        score_args=(--responses "$out" --output "$(dirname "$out")/scores.jsonl")
      fi
      ;;
    --output=*)
      out="${args[i]#--output=}"
      score_args=(--responses "$out" --output "$(dirname "$out")/scores.jsonl")
      ;;
  esac
done

status=0
uv run python -m benchmarks.marquette_12sl.run \
  --config "$CONFIG" \
  --provider sglang --model "$MODEL" \
  --sglang-url "$SGLANG_URL" \
  --delineator-checkpoint "$RUNET_CHECKPOINT" \
  --classifier-checkpoint "$W2V_CHECKPOINT" \
  "$@" || status=$?

uv run python -m benchmarks.marquette_12sl.score "${score_args[@]}"
exit "$status"
