#!/usr/bin/env bash
set -euo pipefail

run_name=${EKO_RUN_NAME:-qwen3.8-27b}
status=0
for lead in 12-lead single-lead-I single-lead-II; do
  run_dir="benchmark-results/ecg_mtd/$lead/$run_name"
  echo "Scoring $run_name / $lead"
  uv run python -m benchmarks.ecg_mtd.score \
    --config "benchmarks/ecg_mtd/experiments/$lead.json" \
    --responses "$run_dir/responses.jsonl" \
    --output "$run_dir/scores.jsonl" \
    "$@" || status=$?
  if (( status > 1 )); then exit "$status"; fi
done
exit "$status"
