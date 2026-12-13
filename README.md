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
Classification uses `w2v` by default; pass `--classifier ecg_founder` with a 12-lead
[ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder) checkpoint instead.
Add `delineation` with `--delineator-checkpoint` for R-U-Net P/QRS/T onsets and offsets
([ECG-Delineation](https://github.com/ELM-Research/ECG-Delineation)).
Measurements use R-U-Net by default and also require `--delineator-checkpoint`;
use `--delineator neurokit` for ECG-Agent's NeuroKit2 method.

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

Set `leads` in the experiment JSON, for example `["III", "V1"]`, or pass
`--leads III V1` to override it. Omit the setting for all 12 leads, or pass
`--leads all` to override a configured subset.

Set `run.ecg_image` to `true` (or pass `--ecg-image`) to plot the selected leads
on a fixed 12-lead ECG grid (leaving unselected panels blank) and pass the PNG
directly to the agent once at turn 0. Any configured tools continue reading
waveforms from `record.mat`. Use the `*-image-muse.json` configs for image-only
runs.

Eko zeros unselected channels before staging the ECG for the agent. The
classifier uses the selected waveforms. Measurements use Lead II when selected,
or the first selected lead in standard ECG order. Lead I-only and Lead II-only
classification retain ECG-Agent's diagnosis lists. Other selections use the full
classifier label set.

From the repository root, with SGLang serving `Qwen/Qwen3.8-27B` on port 30001,
run the commands below. Pass `--ecg-dir` and `--classifier-checkpoint` to
`run_sglang.sh` if your paths differ from the cluster defaults.

```bash
uv sync
bash scripts/run_sglang.sh

export OPENROUTER_API_KEY="your-key"
bash scripts/eval.sh
```

See [toolbox/README.md](toolbox/README.md) to add or ablate tools in regular and benchmark runs.

## ECG-QA

[ECG-QA](https://github.com/Jwoo5/ecg-qa) asks questions about PTB-XL ECGs, each with a
fixed set of answer options. Eko runs its single-ECG test questions with the same tools
and paradigms, and scores them by exact match.

Check out the test questions:

```bash
git clone --filter=blob:none --no-checkout https://github.com/Jwoo5/ecg-qa ~/data/ecg-qa
cd ~/data/ecg-qa
git sparse-checkout set --no-cone \
  /ecgqa/ptbxl/paraphrased/test/ /ecgqa/ptbxl/template/test/ \
  /ecgqa/ptbxl/answers_for_each_template.csv /llm_modeling/examples/sampled_ecgqa_ids.txt
git checkout 73386bb
```

Run and score from the repository root.

```bash
uv run python -m benchmark.run --config benchmark/experiments/ecg-qa-codeact.json \
  --dataset ~/data/ecg-qa --ecg-dir <mat_files> --model <model> \
  --classifier-checkpoint <checkpoint> --delineator-checkpoint <checkpoint>

uv run python -m benchmark.ecg_qa.score --config benchmark/experiments/ecg-qa-codeact.json \
  --dataset ~/data/ecg-qa
```

The default questions are the 4,102 single-ECG ones in the 10% test sample the ECG-QA
authors used for their LLM experiments. Pass `--questions all` for all 41,093.
