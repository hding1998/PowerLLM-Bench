# Datasets

All datasets are public; we bundle the small/medium ones and point to the source for the
large UCI file. Loaders: `../code/src/data/`.

| Folder/file | Dataset | Task | Size | Source & license |
|---|---|---|---|---|
| `ElecBench/*.jsonl` | ElecBench (power knowledge/dispatch QA, 288 items, 24 trust metrics) | T1 | ~145 KB | Zhou et al., PESGM 2025; arXiv:2407.05365 |
| `ETT-small/ETTh1,h2,m1,m2.csv` | Electricity Transformer Temperature (load + oil-temp) | T2 | ~25 MB | Zhou et al., Informer, AAAI 2021; CC-BY |
| `16PQDs_480_NoNoise.mat` | 16-class power-quality disturbances (480/class, len-640) | T3 | 20 MB | Igual et al., Electric Power Systems Research 2021 |
| `HuggingFace/*.jsonl` | ARC-Easy, BoolQ, OpenBookQA, RTE, SST-2, CoLA | C0 | ~3.4 MB | respective HF datasets / GLUE |
| *(not bundled)* | **UCI Individual Household Electric Power Consumption** (2,075,259 min rows) | T2 (hard) | 127 MB | UCI ML Repository; download and place at `data/raw/UCI/household_power_consumption.txt` |

## Raw vs. derived
- **Raw** = the files above (as released by their authors), unmodified.
- **Derived/experimental** = everything in `../result/` (frontier scores, RCO outputs,
  significance tests, etc.), produced by the code from the raw data + LLM inferences.
- Forecasting windows, z-scoring (train-stats only), PQD stratified split, and ElecBench
  per-metric stratification are computed on the fly by the loaders (no extra files).

## Sanity counts (verified by `code/scripts/check_data.py`)
ETTh1=17420 rows×8; UCI=2,075,259 rows; PQD=7680 signals (16 classes × 480, len 640);
ElecBench=288 items × 24 metrics; HF counts arc=2376/boolq=3270/cola=1043/obqa=500/rte=277/sst2=872.
