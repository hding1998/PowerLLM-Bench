"""Unified, cached chat client for local Ollama and cloud OpenAI-compatible APIs.

Every (model, prompt, params) call is hashed and cached to disk so the full
experiment grid is resumable and re-runs cost zero API calls.
"""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path

import requests

from ..config import OLLAMA_HOST, CLOUD, CACHE, is_reasoning, REASONING_MIN_TOKENS

DEFAULT_TIMEOUT = 600


def _key(model, prompt, system, params):
    h = hashlib.sha256()
    blob = json.dumps([model, prompt, system, params], sort_keys=True, ensure_ascii=False)
    h.update(blob.encode("utf-8"))
    return h.hexdigest()


def _cache_path(model, key) -> Path:
    safe = model.replace(":", "_").replace("/", "_")
    d = CACHE / safe
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


class LLMClient:
    """model name = ollama tag (e.g. 'qwen2.5:14b') or cloud key ('deepseek')."""

    def __init__(self, model: str, temperature: float = 0.0,
                 max_tokens: int = 1024, num_ctx: int | None = None,
                 use_cache: bool = True, reasoning_budget: bool = True):
        self.model = model
        self.is_cloud = model in CLOUD
        self.params = {"temperature": temperature, "max_tokens": max_tokens}
        if num_ctx:
            self.params["num_ctx"] = num_ctx
        self.use_cache = use_cache
        # reasoning_budget=False: do NOT inflate <think> budget (for numeric/short
        # tasks where a reasoning model only needs a short answer; avoids 3072-token
        # overthinking that makes T2/T3/C0 ~6x slower). Not part of the cache key.
        self.reasoning_budget = reasoning_budget

    # ---- public ----
    def chat(self, prompt: str, system: str | None = None, retries: int = 3) -> dict:
        key = _key(self.model, prompt, system, self.params)
        cp = _cache_path(self.model, key)
        if self.use_cache and cp.exists():
            return json.loads(cp.read_text(encoding="utf-8"))

        last_err = None
        for attempt in range(retries):
            try:
                t0 = time.time()
                text, raw = (self._cloud(prompt, system) if self.is_cloud
                             else self._ollama(prompt, system))
                rec = {"model": self.model, "text": text,
                       "latency_s": round(time.time() - t0, 3),
                       "ts": time.time(), "raw_meta": raw}
                if self.use_cache:
                    cp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                return rec
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(2 * (attempt + 1))
        return {"model": self.model, "text": "", "error": str(last_err),
                "latency_s": None}

    # ---- backends ----
    def _ollama(self, prompt, system):
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        # reasoning models need headroom so <think> doesn't eat the final answer
        num_predict = self.params["max_tokens"]
        if self.reasoning_budget and is_reasoning(self.model) and num_predict < REASONING_MIN_TOKENS:
            num_predict = REASONING_MIN_TOKENS
        opts = {"temperature": self.params["temperature"],
                "num_predict": num_predict}
        if "num_ctx" in self.params:
            opts["num_ctx"] = self.params["num_ctx"]
        r = requests.post(f"{OLLAMA_HOST}/api/chat",
                          json={"model": self.model, "messages": msgs,
                                "stream": False, "options": opts},
                          timeout=DEFAULT_TIMEOUT)
        r.raise_for_status()
        d = r.json()
        return d["message"]["content"], {
            "eval_count": d.get("eval_count"),
            "prompt_eval_count": d.get("prompt_eval_count"),
            "total_duration": d.get("total_duration"),
        }

    def _cloud(self, prompt, system):
        cfg = CLOUD[self.model]
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        r = requests.post(
            f"{cfg['base_url']}/chat/completions",
            headers={"Authorization": f"Bearer {cfg['api_key']}",
                     "Content-Type": "application/json"},
            json={"model": cfg["model"], "messages": msgs,
                  "temperature": self.params["temperature"],
                  "max_tokens": self.params["max_tokens"], "stream": False},
            timeout=DEFAULT_TIMEOUT)
        r.raise_for_status()
        d = r.json()
        usage = d.get("usage", {})
        return d["choices"][0]["message"]["content"], usage


def list_ollama_models():
    r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=30)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]


if __name__ == "__main__":
    print("local models:", list_ollama_models())
    c = LLMClient("smollm:1.7b", max_tokens=64)
    print("ollama:", c.chat("Reply with exactly one word: OK")["text"][:80])
