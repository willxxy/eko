#!/usr/bin/env bash
set -euo pipefail
source scripts/common.sh

export CUDA_VISIBLE_DEVICES=5
# run_leads qwen3.8-27b-free none \
#   --sglang-url http://127.0.0.1:30006 \
#   --paradigm freeform \
#   "$@"

uv run python -m benchmarks.ecg_mtd.run \
  --config benchmarks/ecg_mtd/experiments/single-lead-II.json \
  --ecg-dir "$ECG_DIR" \
  --output benchmark-results/ecg_mtd/single-lead-II/qwen3.8-27b-free/responses.jsonl \
  --tools --sglang-url http://127.0.0.1:30006 --paradigm freeform