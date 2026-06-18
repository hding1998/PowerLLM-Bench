# Code — PowerLLM-Bench framework

Open-source framework for the competence-frontier study and the RCO orchestration method.

## Layout
```
src/
  config.py            paths, model matrix, cloud endpoints (API KEYS REDACTED — set your own)
  data/                loaders: elecbench, ett, uci, pqd_mat, hf
  models/client.py     cached Ollama + cloud (OpenAI-compatible) LLM client; task-aware reasoning budget
  serialize/numeric.py numeric serialization protocols (CSV / LLMTime) + signal features
  baselines/           forecast (DLinear, PatchTST, seasonal-naive); pqd_cnn (DeepCNN, BiLSTM, PQDSpecialist)
  tasks/               t1_qa, t2_forecast, t3_pqd, c0_general
  eval/                metrics, extract, judge (LLM-as-judge), stats (bootstrap/Wilcoxon)
  agent/               loop, loop_dispatch, loop_forecast, verifier, tools (Retriever/SpecialistForecaster), corpus
  hybrid/              rco (Reliability-Calibrated Orchestration), ods/ods2 (decision systems), coupling
scripts/               experiment runners + pipelines (see EXPERIMENT_METHODOLOGY.md §6)
```

## Setup
```
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
# install Ollama, pull models (see ../EXPERIMENT_METHODOLOGY.md §4)
# set DEEPSEEK_API_KEY / MINIMAX_API_KEY (env or src/config.py — keys are redacted in this release)
```

## Run (resumable; LLM calls are disk-cached)
```
python -m scripts.check_data          # dataset sanity
python -m scripts.preflight           # 20-component end-to-end validation
python -m scripts.run_pipeline        # full main study (17 stages)
python -m scripts.run_reinforce       # rigor / significance
python -m scripts.run_strengthen_all  # RCO strengthening
python -m scripts.make_figures        # figures + result/SUMMARY.md
```

## Core method (RCO)
`src/hybrid/rco.py`: per-instance reliability gate (specialist confidence/entropy + LLM
self-consistency) → routing → conformal selective layer (risk-controlled abstention).
Faithfulness is structural (committed label always comes from an expert).
