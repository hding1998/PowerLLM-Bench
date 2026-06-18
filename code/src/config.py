"""Central paths and configuration for PowerLLM-Bench."""
from __future__ import annotations
import os
from pathlib import Path

# --- Roots ---
# ROOT = <repo>/code ; the bundled data lives at <repo>/data
ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
# Optional: large not-bundled files (e.g. UCI) may be placed under data/raw/
DATA_RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = ROOT / "results" / "llm_cache"
for _p in (RESULTS, FIGURES, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

# --- Dataset paths (bundled unless noted) ---
ETT_DIR = DATA_DIR / "ETT-small"
UCI_TXT = DATA_RAW / "UCI" / "household_power_consumption.txt"   # not bundled; see data/DATA_README.md
PQD_MAT = DATA_DIR / "16PQDs_480_NoNoise.mat"
ELECBENCH_DIR = DATA_DIR / "ElecBench"
HF_DIR = DATA_DIR / "HuggingFace"

# --- Ollama ---
_oh = os.environ.get("OLLAMA_HOST", "http://localhost:11434").strip()
if _oh in ("", "0.0.0.0:11434", "0.0.0.0"):
    _oh = "http://localhost:11434"
if not _oh.startswith("http"):
    _oh = "http://" + _oh
OLLAMA_HOST = _oh

# --- Cloud APIs (OpenAI-compatible endpoints) ---
CLOUD = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "api_key": os.environ.get("DEEPSEEK_API_KEY", "YOUR_API_KEY_HERE"),
        "model": "deepseek-chat",
    },
    "kimi": {
        "base_url": "https://api.moonshot.cn/v1",
        "api_key": os.environ.get("KIMI_API_KEY", "YOUR_API_KEY_HERE"),
        "model": "moonshot-v1-8k",
    },
    "minimax": {
        "base_url": "https://api.minimaxi.com/v1",
        "api_key": os.environ.get("MINIMAX_API_KEY", "YOUR_API_KEY_HERE"),
        "model": "abab6.5s-chat",
    },
}

# --- Model matrix ---
# Main ladder: local <=14b. Frontier probe: big quantized + cloud.
LADDER_QWEN = [           # cleanest controlled size ladder (params in B)
    ("qwen2.5:1.5b", 1.5), ("qwen2.5:3b", 3.0), ("qwen2.5:14b", 14.0),
    ("qwen3.5:0.8b", 0.8), ("qwen3.5:2b", 2.0), ("qwen3.5:9b", 9.0),
]
LADDER_REASONING = [      # reasoning axis
    ("deepseek-r1:1.5b", 1.5), ("deepseek-r1:7b", 7.0), ("deepseek-r1:14b", 14.0),
]
LADDER_OTHER = [          # cross-family diversity (<=14b)
    ("llama3.1:8b", 8.0), ("llama3.2:3b", 3.0), ("phi4-mini:3.8b", 3.8),
    ("gemma2:2b", 2.0), ("qwen2.5-coder:1.5b", 1.5), ("smollm:1.7b", 1.7),
]
MAIN_LADDER = LADDER_QWEN + LADDER_REASONING + LADDER_OTHER

FRONTIER_LOCAL = [
    ("qwen3.5:27b", 27.0), ("qwen3.5:35b", 35.0), ("qwen3.6:35b", 35.0),
    ("glm-4.7-flash:q8_0", 47.0), ("nemotron-cascade-2:latest", 32.0),
]
# kimi (.cn endpoint) unreachable from this network (SSL EOF); kept for completeness.
FRONTIER_CLOUD = ["deepseek", "minimax"]

EMBED_MODELS = ["bge-m3:latest", "qwen3-embedding:latest"]
JUDGE_MODEL_CLOUD = "deepseek"   # LLM-as-judge uses a cloud model distinct from most tested ones

# Reasoning models emit <think> traces that consume the token budget; give them
# more room so the final answer isn't truncated (preflight confirmed 2048 works).
REASONING_MODELS = {
    "deepseek-r1:1.5b", "deepseek-r1:7b", "deepseek-r1:14b",
    "qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:9b", "qwen3.5:27b", "qwen3.5:35b",
    "qwen3.6:35b", "glm-4.7-flash:q8_0", "nemotron-cascade-2:latest",
}
REASONING_MIN_TOKENS = 3072   # thinking models need room to emit an answer AFTER <think>
                              # (1024 gave 91% empty content); 3072 keeps answers valid


def is_reasoning(model: str) -> bool:
    return model in REASONING_MODELS
