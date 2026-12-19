# Agentic ECG Interpretation

## System Configuration

### WILLIAM's Configs:

RHEL system with 8xH100 NVL GPUs.

- `nvcc --version` == cuda132
- `nvidia-smi` Driver Version == 570.158.01
- `nvidia-smi` CUDA Version == 13.2
- I had to upgrade my gcc version to 13. If you run into any kind of gcc bug, let me know and I can try to help.

For SGLANG hosting:
- `sglang` version is 0.5.14. We built it locally via cloning the repo.
- `sglang_kernel` version is 0.4.4+cu129. Somehow this doesn't break (12 and 13 are I think bidirectionally compatible so maybe this is the case? But not sure.). We should make it consistent, but for now, lets not worry about this since it works lol.
- `SGL DeepGEMM` 0.1.3+cu129. Similar situation to above but works! I think this one is the one coupled together with `sglang_kernel`.
- `triton` version is 3.6.0. Make sure to delete the `.triton` folder before installation if you used triton before. Triton has this nasty behavior of using old cached things even on fresh new installs on new environment.
- `transformers` version 5.8.1. This is important so make sure to get this exact version. If you don't you may end up to some kind of "config doesn't exist" bug (I did).

For EKO:
Just use the uv.lock and pyprojec.toml files as reference. I just `uv venv` then `source .venv/bin/activate` then `uv sync` in side the eko repo.

## Backends
We support a couple of backends for the agent.
- huggingface
- sglang
- openrouter

### SGLANG
Honestly, SGLANG reminds me of old pytorch where just installing it is a pain in the ***. BUT, after doing it a couple times I found many workarounds and got a working MACHINE specific config. Since SGLANG touches a lot of low level stuff, having a machine specific installation process is quite common. Therefore, what I suggest is to go to sglang and just try to install it using their documented way. If it doesn't work, just let me know and I can try to help debug.

For hosting sglang, this is done completely in another folder and environment. Just set it up, and follow their direction of hosting a llm. It should look something like this in their repo

```
#!/usr/bin/env bash

export FLASHINFER_USE_CUDA_NORM=1
MULTINODE=${NNODES:+--nnodes $NNODES --node-rank $NODE_RANK --dist-init-addr $DIST_INIT_ADDR}
sglang serve \
    --model-path "${MODEL:-Qwen/Qwen3.8-27B}" \
    --host 0.0.0.0 --port "${PORT:-30001}" \
    --tp-size "${TP:-1}" --dp-size "${DP:-1}" \
    --cuda-graph-max-bs "${CUDA_GRAPH_BS:-256}" \
    ${MEM_FRAC:+--mem-fraction-static $MEM_FRAC} $MULTINODE
```

If you have questions, explore the sglang documentation/code or take a look at this [repo](https://github.com/willxxy/sglang-play) where i document some common failures and interesting observations (e.g., why we need export FLASHINFER_USE_CUDA_NORM=1 lol).

## Running Eko

The default provider is `sglang`. Every provider requires `--model`.
Measurement and classification are enabled by default. Classification requires
`--classifier-checkpoint`; use `--tools measurement` or bare `--tools` to omit it.
Select measurements by name for separate calls, for example `--tools heart_rate qtc_interval`.
Classification uses `w2v` by default; pass `--classifier ecg_founder` with a 1-lead or 12-lead
[ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder) checkpoint instead.
Add `delineation` with `--delineator-checkpoint` for R-U-Net P/QRS/T onsets and offsets
([ECG-Delineation](https://github.com/ELM-Research/ECG-Delineation)).
Measurements use ECG-Agent's NeuroKit2 method by default; pass `--delineator runet`
with `--delineator-checkpoint` to use R-U-Net instead.

The pipeline is `host.py` (provider, sandbox) → `eko.py` (model → Python
→ result → model). `ui.py` handles the terminal. The model and its credentials
stay in the host. Background processes send text or images through `EKO_SESSION`;
`EKO_WORLD` connects an optional external world socket.

Use OpenRouter with `OPENROUTER_API_KEY` set:

```bash
OPENROUTER_API_KEY=$API_KEY uv run python host.py --provider openrouter \
--model nvidia/nemotron-3-ultra-550b-a55b:free --classifier-checkpoint /path/to/checkpoint.pt
```

Load a Hugging Face chat model by repository ID or local directory:

```bash
uv run python host.py --provider huggingface --model Qwen/Qwen3.5-0.8B \
--classifier-checkpoint /path/to/checkpoint.pt
```

Connect to an SGLang server you already run in a separate environment:

```bash
uv run python host.py --provider sglang \
--model Qwen/Qwen3.8-27B \
--sglang-url http://127.0.0.1:30001 \
--classifier-checkpoint /path/to/checkpoint.pt
```

For Qwen3 reasoning models, launch SGLang with `--reasoning-parser qwen3` to
[separate reasoning from final content](https://docs.sglang.io/docs/advanced_features/separate_reasoning).

## ECG-Agent adaptation

Eko adapts ECG-Agent's measurement method and adds a separately trained ECG
classifier. Measurements keep ECG-Agent's beat count, sanity ranges, and medians;
`--delineator neurokit` also keeps its NeuroKit2 delineation.
[ECG-Agent](https://github.com/gustmd0121/ECG-Agent)

We also pretrained and finetuned w2v-cmsc, the classification tool. The checkpoints are available on [huggingface](https://huggingface.co/ELM-Research/models).

## Benchmark experiments

We evaluate response accuracy/completeness,
tool faithfulness, dialogue naturalness, and CEFR adherence. NAP and explanation
TIoU are excluded. Each uses the original test questions, generated history, and
the corresponding published `-gt` dataset as judge references.

### Qwen3.8-27B

Serve one `Qwen/Qwen3.8-27B` replica per GPU in your SGLang environment.
Use the ports below. Native needs structured tool calls and both plot runs
need image input. The scripts connect to the servers you start.

| GPU | Port | Script in `scripts/` | Setup | `EKO_RUN_NAME` |
| --- | --- | --- | --- | --- |
| 0 | 30001 | `run_sglang.sh` | CodeAct, NeuroKit2 + W2V | `qwen3.8-27b` |
| 1 | 30002 | `run_runet_ecgfounder.sh` | R-U-Net + ECGFounder | `qwen3.8-27b-runet-ecgfounder` |
| 2 | 30003 | `run_runet_w2v.sh` | R-U-Net + W2V | `qwen3.8-27b-runet-w2v` |
| 3 | 30004 | `run_plot.sh` | CodeAct + plot, NeuroKit2 + W2V | `qwen3.8-27b-neurokit-w2v-image` |
| 4 | 30005 | `run_native.sh` | Native, NeuroKit2 + W2V | `qwen3.8-27b-native` |
| 5 | 30006 | `run_freeform.sh` | Freeform, no tools | `qwen3.8-27b-free` |
| 6 | 30007 | `run_neurokit_ecgfounder.sh` | NeuroKit2 + ECGFounder | `qwen3.8-27b-neurokit-ecgfounder` |
| 7 | 30008 | `run_plot_no_tools.sh` | CodeAct + plot, no tools | `qwen3.8-27b-image` |

### Other Qwen models

For model-size comparisons (CodeAct, NeuroKit2 + W2V), serve each model on its
assigned GPU and port alongside `run_sglang.sh` on GPU 0 / port 30001.

| GPU | Port | Script in `scripts/` | Model | `EKO_RUN_NAME` |
| --- | --- | --- | --- | --- |
| 1 | 30002 | `run_qwen3_32b.sh` | `Qwen/Qwen3-32B` | `qwen3-32b` |
| 2 | 30003 | `run_qwen3.5_4b.sh` | `Qwen/Qwen3.5-4B` | `qwen3.5-4b` |
| 3 | 30004 | `run_qwen3.5_9b.sh` | `Qwen/Qwen3.5-9B` | `qwen3.5-9b` |
| 4 | 30005 | `run_qwen3.5_27b.sh` | `Qwen/Qwen3.5-27B` | `qwen3.5-27b` |

Run one script at a time from the repository root. Each runs 12-lead, Lead I,
then Lead II sequentially using [three shared configs](benchmark/experiments).
[Cluster paths](scripts/common.sh) include separate 12-lead and single-lead
ECGFounder checkpoints. Results go to `benchmark-results/<lead>/<run name>/`.

Both plot runs use `--ecg-image` to pass a PNG once at turn 0 on a fixed grid
with unselected panels blank. The no-tools variant still has Python access
to `record.mat`.

For custom runs, set `leads` in the JSON, for example `["III", "V1"]`,
or pass `--leads III V1`. Use `--leads all` for all 12 leads.

Eko zeros unselected channels before staging the ECG for the agent. The
classifier uses the selected waveforms. Measurements use Lead II when selected,
or the first selected lead in standard ECG order. Lead I-only and Lead II-only
classification retain ECG-Agent's diagnosis lists. Other selections use the full
classifier label set.

### Generation and judging

Run the baseline from the repository root.

```bash
uv sync
bash scripts/run_sglang.sh

export OPENROUTER_API_KEY="your-key"
bash scripts/eval.sh
```

For other experiments, set `EKO_RUN_NAME` when scoring. Here is the native run.

```bash
bash scripts/run_native.sh
EKO_RUN_NAME=qwen3.8-27b-native bash scripts/eval.sh
```

Pass `--max-samples 3` to both commands for a small run. Use `--dry-run`
with `eval.sh` to estimate the cost of scoring saved responses.

To generate all eight `Qwen3.8-27B` experiments one at a time, run

```bash
for script in \
  scripts/run_sglang.sh \
  scripts/run_runet_ecgfounder.sh \
  scripts/run_runet_w2v.sh \
  scripts/run_plot.sh \
  scripts/run_native.sh \
  scripts/run_freeform.sh \
  scripts/run_neurokit_ecgfounder.sh \
  scripts/run_plot_no_tools.sh; do
  bash "$script"
done
```

To generate the four other Qwen model runs one at a time, run

```bash
for script in scripts/run_qwen*.sh; do bash "$script"; done
```

Each lead set uses the same responses for all three OpenRouter judges.
[Muse Ember](https://openrouter.ai/meta/muse-ember) writes `scores.jsonl`.
[DeepSeek V4.1 Flash](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017)
and [MiniMax M4](https://openrouter.ai/minimax/minimax-m4) each write
`scores-<provider>-<model>.jsonl`. Each judge resumes independently.
`scores.mean.summary.json` averages tasks scored by all three judges and
counts other eligible tasks as `unmatched`.

`--batch-size` limits concurrent requests across judges (default 8).
Transient failures and malformed scores get up to two retries. Rerun the
same command to retry missing or failed dialogues or scores.

See [toolbox/README.md](toolbox/README.md) to add or ablate tools in regular and benchmark runs.

## ECG-QA

[ECG-QA](https://github.com/Jwoo5/ecg-qa) asks questions about PTB-XL ECGs, each with a
fixed set of answer options. Eko runs the test questions in `benchmark/ecg_qa/test.json`
with the same tools and paradigms, and scores them by exact match.

Run and score from the repository root.

```bash
uv run python -m benchmark.run --config benchmark/experiments/ecg-qa-codeact.json \
  --ecg-dir <mat_files> --model <model> \
  --classifier-checkpoint <checkpoint> --delineator-checkpoint <checkpoint>

uv run python -m benchmark.ecg_qa.score --config benchmark/experiments/ecg-qa-codeact.json
```

The test questions are from [OpenTSLM](https://arxiv.org/abs/2510.02410)'s ECG-QA-CoT
test set.

To rebuild the test file from ECG-QA commit `73386bb` and OpenTSLM's `ecg_qa_cot_test.csv`:

```bash
git clone --filter=blob:none --no-checkout https://github.com/Jwoo5/ecg-qa ~/data/ecg-qa
cd ~/data/ecg-qa
git sparse-checkout set --no-cone \
  /ecgqa/ptbxl/template/test/ /ecgqa/ptbxl/answers_for_each_template.csv
git checkout 73386bb
```

Then, from the repository root:

```bash
uv run python -m benchmark.ecg_qa.prepare --ecg-qa ~/data/ecg-qa \
  --opentslm ecg_qa_cot_test.csv --output benchmark/ecg_qa/test.json
```
