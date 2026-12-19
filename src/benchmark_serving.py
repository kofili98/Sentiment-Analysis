"""Step 6B: Concurrency, latency, throughput, and zero-shot accuracy benchmark.

Benchmarks:
- Track A: Fine-tuned DistilBERT FastAPI server (`--backend distilbert`)
- Track B: Open-weight generative LLMs via OpenAI-compatible endpoints:
    * Ollama  (`--backend ollama`, default model: qwen2.5:3b)
    * vLLM    (`--backend vllm`,   default model: Qwen/Qwen2.5-3B-Instruct)
    * SGLang  (`--backend sglang`, default model: Qwen/Qwen2.5-3B-Instruct)

Reports P50/P95/P99 latency (ms), throughput (req/s and output tokens/s),
strict label-format compliance vs. lenient parseable rate, and sample accuracy.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import yaml

from src.prepare_data import load_imdb_dataframe


SYSTEM_PROMPT = (
    "You are a movie review sentiment classifier. "
    "Respond with a single word: positive or negative."
)


def parse_llm_label_strict(text: str) -> int | None:
    """Strict single-word format check (allows only trailing whitespace/punctuation)."""
    cleaned = text.strip().lower().strip(" .!\"'`")
    if cleaned == "positive":
        return 1
    if cleaned == "negative":
        return 0
    return None


def parse_llm_label(text: str) -> int | None:
    """Lenient fallback parser: accepts any unambiguous mention of positive or negative."""
    strict = parse_llm_label_strict(text)
    if strict is not None:
        return strict
    cleaned = text.strip().lower()
    if cleaned.startswith("positive"):
        return 1
    if cleaned.startswith("negative"):
        return 0
    if "positive" in cleaned and "negative" not in cleaned:
        return 1
    if "negative" in cleaned and "positive" not in cleaned:
        return 0
    return None


async def send_one_request(
    client: httpx.AsyncClient,
    backend: str,
    url: str,
    model_name: str,
    text: str,
    true_label: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        if backend == "distilbert":
            resp = await client.post(url, json={"texts": [text], "max_length": 256})
            resp.raise_for_status()
            data = resp.json()
            pred_str = data["predictions"][0]["label"]
            pred = 1 if pred_str == "positive" else 0
            strict_pred = pred
            out_tokens = 1
        else:
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Review:\n{text[:1500]}"},
                ],
                "temperature": 0.0,
                "max_tokens": 4,
            }
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            strict_pred = parse_llm_label_strict(content)
            pred = parse_llm_label(content)
            out_tokens = int(data.get("usage", {}).get("completion_tokens", 1))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "latency_ms": latency_ms,
            "pred": pred,
            "strict_pred": strict_pred,
            "true_label": true_label,
            "out_tokens": out_tokens,
        }
    except Exception as exc:
        return {
            "ok": False,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "pred": None,
            "strict_pred": None,
            "true_label": true_label,
            "out_tokens": 0,
            "error": str(exc),
        }


async def run_concurrency_level(
    backend: str,
    url: str,
    model_name: str,
    samples: list[tuple[str, int]],
    concurrency: int,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency)

    async with httpx.AsyncClient(timeout=120.0, limits=limits) as client:
        async def bounded_task(text: str, label: int) -> dict[str, Any]:
            async with sem:
                return await send_one_request(client, backend, url, model_name, text, label)

        t_start = time.perf_counter()
        results = await asyncio.gather(*(bounded_task(t, y) for t, y in samples))
        total_sec = time.perf_counter() - t_start

    ok_results = [r for r in results if r["ok"]]
    latencies = np.array([r["latency_ms"] for r in ok_results]) if ok_results else np.array([0.0])
    parsed = [r for r in ok_results if r["pred"] is not None]
    strict_parsed = [r for r in ok_results if r["strict_pred"] is not None]
    correct = sum(1 for r in parsed if r["pred"] == r["true_label"])
    total_tokens = sum(r["out_tokens"] for r in ok_results)

    return {
        "backend": backend,
        "model": model_name,
        "concurrency": concurrency,
        "num_requests": len(samples),
        "success_count": len(ok_results),
        "error_count": len(samples) - len(ok_results),
        "wall_time_sec": round(total_sec, 3),
        "throughput_req_per_sec": round(len(ok_results) / max(total_sec, 1e-6), 2),
        "throughput_tokens_per_sec": round(total_tokens / max(total_sec, 1e-6), 2),
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "p99_ms": round(float(np.percentile(latencies, 99)), 2),
        "strict_format_compliance_rate": round(len(strict_parsed) / max(len(ok_results), 1), 4),
        "parseable_rate": round(len(parsed) / max(len(ok_results), 1), 4),
        "sample_accuracy": round(correct / max(len(parsed), 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark sentiment serving backends.")
    parser.add_argument(
        "--backend",
        choices=["distilbert", "ollama", "vllm", "sglang"],
        required=True,
    )
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--url", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--concurrency", type=int, nargs="+", default=None)
    parser.add_argument("--num-requests", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/serving"))
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    srv_cfg = cfg["serving"]
    url = args.url or srv_cfg[f"{args.backend}_url"]
    if args.model:
        model_name = args.model
    elif args.backend == "distilbert":
        model_name = "distilbert-base-uncased-imdb"
    elif args.backend == "ollama":
        model_name = srv_cfg["ollama_model"]
    else:
        model_name = srv_cfg["vllm_model"]

    concurrency_levels = args.concurrency or srv_cfg["concurrency_levels"]
    num_requests = args.num_requests or int(srv_cfg["num_requests_per_level"])

    df = load_imdb_dataframe(Path(cfg["data"]["raw_csv"]))
    with Path(cfg["data"]["splits_file"]).open("r", encoding="utf-8") as fh:
        test_idx = json.load(fh)["splits"]["test"]

    test_subset = df.iloc[test_idx[:num_requests]]
    samples = list(zip(test_subset["text"].tolist(), test_subset["label"].tolist()))

    rows = []
    for c in concurrency_levels:
        row = asyncio.run(run_concurrency_level(args.backend, url, model_name, samples, c))
        print(json.dumps(row, indent=2))
        rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / f"benchmark_{args.backend}.json"
    with out_file.open("w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print(f"Saved serving benchmark to {out_file}")


if __name__ == "__main__":
    main()
