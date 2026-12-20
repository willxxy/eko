#!/usr/bin/env bash
set -euo pipefail
exec bash scripts/eval_ecg_mtd.sh single-lead-II "$@"
