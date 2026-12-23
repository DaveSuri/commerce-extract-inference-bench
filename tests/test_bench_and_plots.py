"""Unit tests for streaming metrics aggregation, mock load generation, and Pareto plotting."""

from __future__ import annotations

import json
from pathlib import Path

from src.bench.load_gen import run_mock_benchmark
from src.bench.metrics import RequestTrace, summarize_traces
from src.bench.plot_results import plot_concurrency_scaling, plot_pareto_curve


def test_summarize_traces_metrics() -> None:
    traces = [
        RequestTrace(True, 20.0, 220.0, 2.0, 100),
        RequestTrace(True, 40.0, 240.0, 2.0, 100),
        RequestTrace(False, 0.0, 50.0, 0.0, 0, error="timeout"),
    ]
    summary = summarize_traces(
        traces=traces,
        wall_time_s=1.0,
        engine="vllm",
        quantization="fp8",
        concurrency=8,
        gpu_mem_util=0.92,
        prefix_caching=True,
    )
    assert summary["requests"] == 3
    assert summary["error_rate_pct"] == 33.33
    assert summary["ttft_p50_ms"] == 30.0
    assert summary["output_tps"] == 200.0


def test_mock_matrix_and_chart_generation(tmp_path: Path) -> None:
    rows = []
    for engine, quant in [("vllm", "bf16"), ("vllm", "fp8"), ("vllm", "awq-4bit"), ("sglang", "fp8")]:
        for conc in [1, 8, 32, 64]:
            traces, wall = run_mock_benchmark(engine, quant, conc, num_requests=32, gpu_mem_util=0.90, prefix_caching=True)
            rows.append(summarize_traces(traces, wall, engine, quant, conc, 0.90, True))

    bench_json = tmp_path / "bench.json"
    bench_json.write_text(json.dumps(rows), encoding="utf-8")

    conc_png = tmp_path / "concurrency.png"
    plot_concurrency_scaling(rows, conc_png)
    assert conc_png.exists() and conc_png.stat().st_size > 1000

    pareto_png = tmp_path / "pareto.png"
    pareto_pts = [
        {"quantization": r["quantization"], "output_tps": r["output_tps"], "ttft_p95_ms": r["ttft_p95_ms"], "exact_match_pct": 92.0}
        for r in rows
        if r["engine"] == "vllm" and r["concurrency"] == 32
    ]
    plot_pareto_curve(pareto_pts, pareto_png)
    assert pareto_png.exists() and pareto_png.stat().st_size > 1000
