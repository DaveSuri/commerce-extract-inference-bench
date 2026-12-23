"""Latency, TTFT, ITL/TPOT, and throughput aggregation for streaming LLM benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RequestTrace:
    """Timing trace for a single streaming completion request."""

    success: bool
    ttft_ms: float
    total_latency_ms: float
    itl_ms: float
    output_tokens: int
    error: str | None = None


def summarize_traces(
    traces: list[RequestTrace],
    wall_time_s: float,
    engine: str,
    quantization: str,
    concurrency: int,
    gpu_mem_util: float,
    prefix_caching: bool,
) -> dict[str, Any]:
    """Aggregate streaming traces into P50/P95/P99 TTFT, ITL, TPS, and error rate."""
    ok = [t for t in traces if t.success and t.output_tokens > 0]
    total_reqs = len(traces)
    failed = total_reqs - len(ok)

    if not ok:
        return {
            "engine": engine,
            "quantization": quantization,
            "concurrency": concurrency,
            "gpu_mem_util": gpu_mem_util,
            "prefix_caching": prefix_caching,
            "requests": total_reqs,
            "error_rate_pct": 100.0,
            "ttft_p50_ms": 0.0,
            "ttft_p95_ms": 0.0,
            "ttft_p99_ms": 0.0,
            "itl_p50_ms": 0.0,
            "itl_p95_ms": 0.0,
            "output_tps": 0.0,
            "req_per_sec": 0.0,
        }

    ttfts = np.array([t.ttft_ms for t in ok], dtype=np.float64)
    itls = np.array([t.itl_ms for t in ok], dtype=np.float64)
    total_tokens = sum(t.output_tokens for t in ok)
    wall = max(wall_time_s, 1e-6)

    return {
        "engine": engine,
        "quantization": quantization,
        "concurrency": concurrency,
        "gpu_mem_util": gpu_mem_util,
        "prefix_caching": prefix_caching,
        "requests": total_reqs,
        "error_rate_pct": round((failed / max(total_reqs, 1)) * 100.0, 2),
        "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
        "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
        "ttft_p99_ms": round(float(np.percentile(ttfts, 99)), 2),
        "itl_p50_ms": round(float(np.percentile(itls, 50)), 2),
        "itl_p95_ms": round(float(np.percentile(itls, 95)), 2),
        "output_tps": round(total_tokens / wall, 2),
        "req_per_sec": round(len(ok) / wall, 2),
    }
