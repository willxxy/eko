#!/usr/bin/env bash
set -euo pipefail

leads=(12-lead single-lead-I single-lead-II)
case "${1:-}" in
  12-lead|single-lead-I|single-lead-II) leads=("$1"); shift ;;
esac

has_tasks=0
for arg in "$@"; do
  if [[ $arg == --tasks || $arg == --tasks=* ]]; then
    has_tasks=1
    break
  fi
done

status=0
for lead in "${leads[@]}"; do
  for run_dir in "benchmark-results/ecg_mtd/$lead"/*/; do
    [[ -d "$run_dir" ]] || continue
    run_dir=${run_dir%/}
    run_name=$(basename "$run_dir")
    if [[ ! -f "$run_dir/responses.summary.json" ]]; then
      echo "Skipping unfinished $run_name / $lead"
      continue
    fi
    extra=()
    if (( ! has_tasks )) && [[ $run_name != qwen3.8-27b ]]; then
      extra=(--tasks tool_response)
    fi
    echo "Scoring $run_name / $lead${extra:+ (${extra[*]})}"
    uv run python -m benchmarks.ecg_mtd.score \
      --config "benchmarks/ecg_mtd/experiments/$lead.json" \
      --responses "$run_dir/responses.jsonl" \
      --output "$run_dir/scores.jsonl" \
      ${extra[@]+"${extra[@]}"} "$@" || status=$?
    if (( status > 1 )); then exit "$status"; fi
  done
done
exit "$status"
