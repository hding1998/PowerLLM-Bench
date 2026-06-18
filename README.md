# PowerLLM-Bench

A reproducible, disk-cached framework for evaluating large language models (LLMs)
alongside numeric specialist models on power-system tasks, and for orchestrating
heterogeneous experts with calibrated reliability.

> **Status:** research code, pre-publication. Analysis outcomes, paper artifacts,
> and figures are intentionally **not** included in this repository. This repo
> contains the **code** and **benchmark data** only, so that the work can be
> independently reproduced.

## What this repository provides

- A unified, cached LLM client for **local** (Ollama) and **cloud**
  (OpenAI-compatible) backends. Every `(model, prompt, params)` call is hashed
  and cached to disk, so the full experiment grid is **resumable** and reruns
  cost zero extra API calls.
- Loaders and sanity checks for five public power / general datasets.
- Numeric specialist baselines for forecasting and signal classification.
- Four task runners (knowledge/dispatch QA, forecasting, signal classification,
  general-capability control), an LLM-as-judge, and significance utilities.
- The orchestration method and an agentic-loop toolkit.

## Repository layout

```
code/
  src/
    config.py            paths, model matrix, cloud endpoints (API keys REDACTED)
    data/                loaders: elecbench, ett, uci, pqd_mat, hf
    models/client.py     cached Ollama + cloud (OpenAI-compatible) LLM client
    serialize/numeric.py numeric serialization (CSV / LLMTime) + signal features
    baselines/           forecast (DLinear, PatchTST, seasonal-naive)
                         pqd_cnn (DeepCNN, BiLSTM, PQDSpecialist)
    tasks/               t1_qa, t2_forecast, t3_pqd, c0_general
    eval/                metrics, extract, judge, stats (bootstrap / Wilcoxon)
    agent/               loop, loop_dispatch, loop_forecast, verifier, tools, corpus
    hybrid/              rco, ods, ods2, coupling
  scripts/               experiment runners + pipelines
  requirements.txt
data/
  ElecBench/             power knowledge/dispatch QA (4 scenarios, 24 trust metrics)
  ETT-small/             electricity transformer temperature (ETTh1/h2/m1/m2)
  16PQDs_480_NoNoise.mat 16-class power-quality disturbance waveforms
  HuggingFace/           ARC-Easy, BoolQ, OpenBookQA, RTE, SST-2, CoLA (control)
  DATA_README.md         sources, licenses, and per-dataset notes
```

## Datasets

All datasets are public. Small/medium ones are bundled; the large UCI file is
not (see `data/DATA_README.md`).

| Folder / file | Dataset | Notes |
|---|---|---|
| `ElecBench/*.jsonl` | ElecBench | Zhou et al., PESGM 2025 |
| `ETT-small/ETT{h1,h2,m1,m2}.csv` | Electricity Transformer Temperature | Zhou et al., Informer, AAAI 2021 (CC-BY) |
| `16PQDs_480_NoNoise.mat` | 16-class power-quality disturbances | Igual et al., EPSR 2021 |
| `HuggingFace/*.jsonl` | ARC-Easy, BoolQ, OpenBookQA, RTE, SST-2, CoLA | respective HF datasets / GLUE |
| *(not bundled)* | UCI Individual Household Electric Power Consumption | place at `data/raw/UCI/household_power_consumption.txt` |

## Setup

```bash
# 1) PyTorch with CUDA 12.4 (install separately):
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2) Python dependencies:
pip install -r code/requirements.txt

# 3) Install Ollama and pull the models you want to evaluate
#    (see code/src/config.py for the model matrix)

# 4) Set cloud API keys (optional; for cloud models and the LLM-as-judge):
#    set DEEPSEEK_API_KEY=...      (Windows)
#    set MINIMAX_API_KEY=...
#    or edit code/src/config.py — keys are REDACTED in this release
```

> **Note on paths:** `code/src/config.py` contains path defaults. Adjust the
> `ROOT` and dataset paths at the top of that file to match where you placed the
> `data/` folder before running the scripts.

## Usage

```bash
python -m scripts.check_data            # dataset sanity checks
python -m scripts.preflight             # end-to-end smoke test (tiny inputs)
python -m scripts.eda                   # dataset characterization (no LLM calls)
# task runners and pipelines live under scripts/ — see code/README.md
```

LLM calls are disk-cached, so partial runs can be resumed and reruns are free.

## Security note

API keys in `code/src/config.py` are **redacted** (`YOUR_API_KEY_HERE`). Set your
own via environment variables or edit the file before running cloud-dependent
tasks.

## License

- **Code:** MIT — see [LICENSE](LICENSE).
- **Datasets:** each retains its original license (see `data/DATA_README.md` and
  the per-dataset `README.md` files). The LICENSE in this repository applies to
  the code only.
