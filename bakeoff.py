"""OpenRouter model TTFT bake-off. Reads OPENROUTER_API_KEY from env or ./.env
itself (the key never leaves this process). Prints only timings, no secrets.

Run:  uv run python bakeoff.py
"""
import os
import sys
import json
import time
import statistics

import httpx


def load_key() -> str | None:
    k = os.getenv("OPENROUTER_API_KEY")
    if k:
        return k
    try:
        for line in open(os.path.join(os.path.dirname(__file__), ".env")):
            line = line.strip()
            if line.startswith("OPENROUTER_API_KEY"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return None


KEY = load_key()
if not KEY:
    print("No OPENROUTER_API_KEY found in env or ./.env")
    sys.exit(1)

# Candidates: cheap, strong instruction-following, plausibly low TTFT.
MODELS = [
    "google/gemini-2.5-flash-lite",          # current (baseline)
    "google/gemini-2.5-flash-lite:nitro",    # same model, throughput-sorted routing
    "openai/gpt-5-nano",
    "openai/gpt-4.1-nano",
    "openai/gpt-4o-mini",
    "deepseek/deepseek-v4-flash",
    "mistralai/mistral-small-3.2-24b-instruct",
    "google/gemini-2.5-flash",               # bigger sibling, sometimes faster infra
]

# Representative RAG prompt: system + retrieved context + question (~real size).
CONTEXT = (
    "Rahul Krishnan is an MSc Data Science student at Universitaet Trier. He has "
    "about four years of software engineering experience at SAP Labs India "
    "(July 2020 to September 2024), working on Document Compliance tax solutions, "
    "eInvoice systems, and data-protection integration. His MSc thesis is "
    "'Low-Rank Tensor Decomposition for Key-Value Cache Compression in Large "
    "Language Models' (method: JoLT, Joint Lagrangian Tucker), targeting "
    "near-lossless 2x to 3x KV-cache compression. He also ran an independent "
    "research project, FEAR, on asymmetric RLVR rewards for calibration and "
    "abstention using GRPO on Qwen 2.5. He built an Amazon recommender system "
    "(Two-Tower MLP, NDCG@10 0.334) and studied CoT faithfulness."
)
PROMPT = (
    "You are a helpful assistant that answers questions about Rahul Krishnan.\n\n"
    f"Context:\n{CONTEXT}\n\nQuestion: What is Rahul's work experience and what is "
    "his thesis about?\nAnswer:"
)

RUNS = 3
URL = "https://openrouter.ai/api/v1/chat/completions"


def measure(model: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": True,
        "max_tokens": 300,
    }
    t0 = time.time()
    ttft = None
    ntok = 0
    try:
        with httpx.stream(
            "POST", URL,
            headers={"Authorization": f"Bearer {KEY}"},
            json=body, timeout=60.0,
        ) as r:
            if r.status_code != 200:
                return {"error": f"HTTP {r.status_code}: {r.read()[:100]!r}"}
            for line in r.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    j = json.loads(data)
                    delta = j["choices"][0]["delta"].get("content")
                    if delta:
                        if ttft is None:
                            ttft = time.time() - t0
                        ntok += 1
                except Exception:
                    pass
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    return {"ttft": ttft, "total": time.time() - t0, "ntok": ntok}


print(f"{'model':<44} {'ttft(med)':>10} {'ttft(min-max)':>16} {'total(med)':>11} {'ok':>4}")
print("-" * 92)
for m in MODELS:
    results = [measure(m) for _ in range(RUNS)]
    ok = [r for r in results if "error" not in r and r.get("ttft") is not None]
    if not ok:
        err = next((r["error"] for r in results if "error" in r), "no tokens")
        print(f"{m:<44} {'FAIL':>10}   {err[:45]}")
        continue
    ttfts = [r["ttft"] for r in ok]
    totals = [r["total"] for r in ok]
    print(
        f"{m:<44} {statistics.median(ttfts):>9.2f}s "
        f"{min(ttfts):>6.2f}-{max(ttfts):<6.2f}s "
        f"{statistics.median(totals):>10.2f}s {len(ok)}/{RUNS:>2}"
    )
