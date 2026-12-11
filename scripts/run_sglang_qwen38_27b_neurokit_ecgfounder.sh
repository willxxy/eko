#!/usr/bin/env bash

ECG_FOUNDER_12_CHECKPOINT="/p01/whan/eko/12_lead_ECGFounder.pth"
ECG_FOUNDER_1_CHECKPOINT="/p01/whan/eko/1_lead_ECGFounder.pth"

uv run python -m benchmark.run \
  --config benchmark/experiments/single-lead-I-neurokit-ecgfounder-muse.json \
  --provider sglang \
  --model Qwen/Qwen3.8-27B \
  --sglang-url http://127.0.0.1:30001 \
  --output benchmark-results/single-lead-I/qwen3.8-27b-neurokit-ecgfounder/responses.jsonl \
  --classifier-checkpoint "$ECG_FOUNDER_1_CHECKPOINT" \
  --ecg-dir /p01/whan/ecg_agent/ECG-Agent-Play/data/ptbxl_preprocessed/mat_files \
  "$@"

uv run python -m benchmark.run \
  --config benchmark/experiments/single-lead-II-neurokit-ecgfounder-muse.json \
  --provider sglang \
  --model Qwen/Qwen3.8-27B \
  --sglang-url http://127.0.0.1:30001 \
  --output benchmark-results/single-lead-II/qwen3.8-27b-neurokit-ecgfounder/responses.jsonl \
  --classifier-checkpoint "$ECG_FOUNDER_1_CHECKPOINT" \
  --ecg-dir /p01/whan/ecg_agent/ECG-Agent-Play/data/ptbxl_preprocessed/mat_files \
  "$@"

uv run python -m benchmark.run \
  --config benchmark/experiments/12-lead-neurokit-ecgfounder-muse.json \
  --provider sglang \
  --model Qwen/Qwen3.8-27B \
  --sglang-url http://127.0.0.1:30001 \
  --output benchmark-results/12-lead/qwen3.8-27b-neurokit-ecgfounder/responses.jsonl \
  --classifier-checkpoint "$ECG_FOUNDER_12_CHECKPOINT" \
  --ecg-dir /p01/whan/ecg_agent/ECG-Agent-Play/data/ptbxl_preprocessed/mat_files \
  "$@"
