#!/usr/bin/env bash
source scripts/common.sh
uv run python agent_backend_website.py \
--classifier-checkpoint "$W2V_CHECKPOINT" \
--delineator-checkpoint "$RUNET_CHECKPOINT" \
--sglang-url http://127.0.0.1:30003