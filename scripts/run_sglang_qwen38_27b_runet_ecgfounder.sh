#!/usr/bin/env bash

ECG_FOUNDER_CHECKPOINT="/path/to/12_lead_ECGFounder.pth"
RUNET_CHECKPOINT="/path/to/runet_checkpoint.pt"

uv run python -m benchmark.run \
  --config benchmark/experiments/single-lead-I-runet-ecgfounder-muse.json \
  --provider sglang \
  --model Qwen/Qwen3.8-27B \
  --sglang-url http://127.0.0.1:30001 \
  --output benchmark-results/single-lead-I/qwen3.8-27b-runet-ecgfounder/responses.jsonl \
  --classifier-checkpoint "$ECG_FOUNDER_CHECKPOINT" \
  --delineator-checkpoint "$RUNET_CHECKPOINT" \
  --ecg-dir /p01/whan/ecg_agent/ECG-Agent-Play/data/ptbxl_preprocessed/mat_files \
  "$@"

uv run python -m benchmark.run \
  --config benchmark/experiments/single-lead-II-runet-ecgfounder-muse.json \
  --provider sglang \
  --model Qwen/Qwen3.8-27B \
  --sglang-url http://127.0.0.1:30001 \
  --output benchmark-results/single-lead-II/qwen3.8-27b-runet-ecgfounder/responses.jsonl \
  --classifier-checkpoint "$ECG_FOUNDER_CHECKPOINT" \
  --delineator-checkpoint "$RUNET_CHECKPOINT" \
  --ecg-dir /p01/whan/ecg_agent/ECG-Agent-Play/data/ptbxl_preprocessed/mat_files \
  "$@"

uv run python -m benchmark.run \
  --config benchmark/experiments/12-lead-runet-ecgfounder-muse.json \
  --provider sglang \
  --model Qwen/Qwen3.8-27B \
  --sglang-url http://127.0.0.1:30001 \
  --output benchmark-results/12-lead/qwen3.8-27b-runet-ecgfounder/responses.jsonl \
  --classifier-checkpoint "$ECG_FOUNDER_CHECKPOINT" \
  --delineator-checkpoint "$RUNET_CHECKPOINT" \
  --ecg-dir /p01/whan/ecg_agent/ECG-Agent-Play/data/ptbxl_preprocessed/mat_files \
  "$@"
