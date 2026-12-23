"""Async aiohttp SSE load generator for vLLM, SGLang, and llama.cpp servers."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path
from typing import Any

import aiohttp

from src.bench.metrics import RequestTrace, summarize_traces


DEFAULT_SYSTEM_PROMPT = (
    "You are a precision structured-data extraction engine for messy commerce inputs. "
    "Extract product_name, brand, sku_or_order_id, category, price, overall_sentiment, "
    "aspects, action_required, and urgency strictly into valid JSON."
)


def load_prompts(dataset_file: Path | None, n_prompts: int) -> list[list[dict[str, str]]]:
    if dataset_file and dataset_file.exists():
        prompts: list[list[dict[str, str]]] = []
        with dataset_file.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                prompts.append(row["messages"][:2])
                if len(prompts) >= n_prompts:
                    break
        if prompts:
            return prompts

    return [
        [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": f"[OCR_SCAN] SoundPulse Wireless ANC Headphones (SKU: SOU-{1000 + i}) paid $149 - great sound, box arrived crushed"},
        ]
        for i in range(n_prompts)
    ]


async def _stream_one_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
) -> RequestTrace:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    t_start = time.perf_counter()
    t_first: float | None = None
    chunk_times: list[float] = []
    tokens_seen = 0

    try:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=120)) as resp:
            if resp.status != 200:
                body = await resp.text()
                return RequestTrace(False, 0.0, 0.0, 0.0, 0, error=f"HTTP {resp.status}: {body[:120]}")

            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    else:
                        chunk_times.append(now)
                    tokens_seen += 1

        t_end = time.perf_counter()
        if t_first is None or tokens_seen == 0:
            return RequestTrace(False, 0.0, (t_end - t_start) * 1000.0, 0.0, 0, error="Empty stream")

        ttft_ms = (t_first - t_start) * 1000.0
        total_ms = (t_end - t_start) * 1000.0
        itl_ms = ((t_end - t_first) * 1000.0 / max(tokens_seen - 1, 1)) if tokens_seen > 1 else 0.0
        return RequestTrace(True, ttft_ms, total_ms, itl_ms, tokens_seen)
    except Exception as exc:
        return RequestTrace(False, 0.0, (time.perf_counter() - t_start) * 1000.0, 0.0, 0, error=str(exc))


async def run_live_benchmark(
    base_url: str,
    model: str,
    prompts: list[list[dict[str, str]]],
    concurrency: int,
    num_requests: int,
    max_tokens: int,
    temperature: float,
) -> tuple[list[RequestTrace], float]:
    url = base_url.rstrip("/") + "/chat/completions"
    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=max(concurrency * 2, 64))

    async with aiohttp.ClientSession(connector=connector) as session:
        async def _worker(idx: int) -> RequestTrace:
            async with sem:
                msgs = prompts[idx % len(prompts)]
                return await _stream_one_request(session, url, model, msgs, max_tokens, temperature)

        t0 = time.perf_counter()
        traces = await asyncio.gather(*[_worker(i) for i in range(num_requests)])
        wall = time.perf_counter() - t0
    return list(traces), wall


def run_mock_benchmark(
    engine: str,
    quantization: str,
    concurrency: int,
    num_requests: int,
    gpu_mem_util: float,
    prefix_caching: bool,
) -> tuple[list[RequestTrace], float]:
    """Deterministic simulator for CI/dry-run testing without a live GPU server."""
    rng = random.Random(hash((engine, quantization, concurrency, gpu_mem_util, prefix_caching)) & 0xFFFFFFFF)
    speed_mult = {"bf16": 1.0, "fp8": 1.85, "awq-4bit": 2.45, "gguf-q4km": 1.65}.get(quantization, 1.0)
    cache_mult = 0.62 if prefix_caching else 1.0
    engine_mult = 0.90 if engine == "sglang" and prefix_caching else 1.0

    base_ttft = (28.0 + concurrency * 2.4) * cache_mult * engine_mult / (speed_mult**0.5)
    base_itl = (16.5 + concurrency * 0.35) / speed_mult
    tokens_per_req = 110

    traces: list[RequestTrace] = []
    for _ in range(num_requests):
        ttft = max(8.0, base_ttft * rng.uniform(0.82, 1.25))
        itl = max(3.0, base_itl * rng.uniform(0.85, 1.20))
        traces.append(RequestTrace(True, ttft, ttft + itl * tokens_per_req, itl, tokens_per_req))

    # Effective wall time scales sub-linearly with concurrency up to saturation
    effective_batch = min(concurrency, 48 if gpu_mem_util >= 0.90 else 32)
    wall_time = (num_requests / effective_batch) * ((base_ttft + base_itl * tokens_per_req) / 1000.0)
    return traces, wall_time


def main() -> None:
    parser = argparse.ArgumentParser(description="Run streaming LLM serving benchmark.")
    parser.add_argument("--base-url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--model", type=str, default="qwen2.5-7b-sft-dpo")
    parser.add_argument("--dataset-file", type=Path, default=None)
    parser.add_argument("--engine", type=str, default="vllm")
    parser.add_argument("--quantization", type=str, default="bf16")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument("--num-requests", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--gpu-mem-util", type=float, default=0.90)
    parser.add_argument("--prefix-caching", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Run deterministic local simulation without a GPU server.")
    parser.add_argument("--output-json", type=Path, default=Path("results/bench_results.json"))
    args = parser.parse_args()

    prompts = load_prompts(args.dataset_file, n_prompts=max(args.num_requests, 64))
    results: list[dict[str, Any]] = []

    for conc in args.concurrency:
        if args.mock:
            traces, wall = run_mock_benchmark(
                engine=args.engine,
                quantization=args.quantization,
                concurrency=conc,
                num_requests=args.num_requests,
                gpu_mem_util=args.gpu_mem_util,
                prefix_caching=args.prefix_caching,
            )
        else:
            traces, wall = asyncio.run(
                run_live_benchmark(
                    base_url=args.base_url,
                    model=args.model,
                    prompts=prompts,
                    concurrency=conc,
                    num_requests=args.num_requests,
                    max_tokens=args.max_tokens,
                    temperature=0.0,
                )
            )
        summary = summarize_traces(
            traces=traces,
            wall_time_s=wall,
            engine=args.engine,
            quantization=args.quantization,
            concurrency=conc,
            gpu_mem_util=args.gpu_mem_util,
            prefix_caching=args.prefix_caching,
        )
        results.append(summary)
        print(json.dumps(summary))

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
