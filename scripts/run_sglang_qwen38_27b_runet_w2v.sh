#!/usr/bin/env bash

W2V_CHECKPOINT="/path/to/w2v_checkpoint.pt"
RUNET_CHECKPOINT="/path/to/runet_checkpoint.pt"

uv run python -m benchmark.run \
  --config benchmark/experiments/single-lead-I-runet-w2v-muse.json \
  --provider sglang \
  --model Qwen/Qwen3.8-27B \
  --sglang-url http://127.0.0.1:30001 \
  --output benchmark-results/single-lead-I/qwen3.8-27b-runet-w2v/responses.jsonl \
  --classifier-checkpoint "$W2V_CHECKPOINT" \
  --delineator-checkpoint "$RUNET_CHECKPOINT" \
  --ecg-dir /p01/whan/ecg_agent/ECG-Agent-Play/data/ptbxl_preprocessed/mat_files \
  "$@"

uv run python -m benchmark.run \
  --config benchmark/experiments/single-lead-II-runet-w2v-muse.json \
  --provider sglang \
  --model Qwen/Qwen3.8-27B \
  --sglang-url http://127.0.0.1:30001 \
  --output benchmark-results/single-lead-II/qwen3.8-27b-runet-w2v/responses.jsonl \
  --classifier-checkpoint "$W2V_CHECKPOINT" \
  --delineator-checkpoint "$RUNET_CHECKPOINT" \
  --ecg-dir /p01/whan/ecg_agent/ECG-Agent-Play/data/ptbxl_preprocessed/mat_files \
  "$@"

uv run python -m benchmark.run \
  --config benchmark/experiments/12-lead-runet-w2v-muse.json \
  --provider sglang \
  --model Qwen/Qwen3.8-27B \
  --sglang-url http://127.0.0.1:30001 \
  --output benchmark-results/12-lead/qwen3.8-27b-runet-w2v/responses.jsonl \
  --classifier-checkpoint "$W2V_CHECKPOINT" \
  --delineator-checkpoint "$RUNET_CHECKPOINT" \
  --ecg-dir /p01/whan/ecg_agent/ECG-Agent-Play/data/ptbxl_preprocessed/mat_files \
  "$@"
