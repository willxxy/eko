#!/usr/bin/env bash
set -euo pipefail

uv run python -m benchmarks.marquette_12sl.eval_rules "$@"
