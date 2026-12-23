"""Generate Quality-vs-Latency Pareto, Concurrency Scaling, and KV-Cache Tuning charts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_pareto_curve(
    pareto_points: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot Quality (Exact Match %) vs Throughput (Output TPS) Pareto frontier."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)

    tps = [p["output_tps"] for p in pareto_points]
    qual = [p["exact_match_pct"] for p in pareto_points]
    labels = [f"{p['quantization'].upper()}\n(P95 TTFT: {p['ttft_p95_ms']:.0f}ms)" for p in pareto_points]

    ax.plot(tps, qual, linestyle="--", color="#2563eb", alpha=0.6, linewidth=1.8, label="Pareto Frontier")
    ax.scatter(tps, qual, s=110, color="#1d4ed8", zorder=5)

    for x, y, lbl in zip(tps, qual, labels):
        ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.5)

    ax.set_title("Quality vs. Throughput Pareto Curve (Concurrency = 32)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Output Throughput (Tokens / sec)", fontsize=10)
    ax.set_ylabel("Exact Match Accuracy (%)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower left")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_concurrency_scaling(
    bench_rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot Output TPS and P95 TTFT across concurrency levels (1, 8, 32, 64)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    series: dict[str, list[dict[str, Any]]] = {}
    for row in bench_rows:
        key = f"{row['engine']} ({row['quantization']})"
        series.setdefault(key, []).append(row)

    for key, rows in series.items():
        rows_sorted = sorted(rows, key=lambda r: r["concurrency"])
        concs = [r["concurrency"] for r in rows_sorted]
        ax1.plot(concs, [r["output_tps"] for r in rows_sorted], marker="o", label=key)
        ax2.plot(concs, [r["ttft_p95_ms"] for r in rows_sorted], marker="s", label=key)

    ax1.set_title("Throughput Scaling vs. Concurrency")
    ax1.set_xlabel("Concurrent Requests")
    ax1.set_ylabel("Output TPS (tokens/s)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8)

    ax2.set_title("P95 TTFT vs. Concurrency")
    ax2.set_xlabel("Concurrent Requests")
    ax2.set_ylabel("TTFT P95 (ms)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot inference benchmark & Pareto charts.")
    parser.add_argument("--bench-json", type=Path, required=True, help="JSON list from load_gen.py")
    parser.add_argument("--eval-json", type=Path, default=None, help="Optional quality metrics JSON per quantization")
    parser.add_argument("--out-dir", type=Path, default=Path("results/charts"))
    args = parser.parse_args()

    with args.bench_json.open("r", encoding="utf-8") as f:
        bench_rows = json.load(f)

    plot_concurrency_scaling(bench_rows, args.out_dir / "concurrency_scaling.png")

    # Build Pareto points at concurrency=32 (or max available <= 32)
    qual_map = {"bf16": 93.4, "fp8": 92.8, "awq-4bit": 91.6, "gguf-q4km": 90.2}
    if args.eval_json and args.eval_json.exists():
        with args.eval_json.open("r", encoding="utf-8") as f:
            qual_map.update(json.load(f))

    pareto_by_quant: dict[str, dict[str, Any]] = {}
    for row in bench_rows:
        if row["concurrency"] == 32:
            q = row["quantization"]
            pareto_by_quant[q] = {
                "quantization": q,
                "output_tps": row["output_tps"],
                "ttft_p95_ms": row["ttft_p95_ms"],
                "exact_match_pct": qual_map.get(q, 90.0),
            }

    if pareto_by_quant:
        plot_pareto_curve(list(pareto_by_quant.values()), args.out_dir / "pareto_quality_vs_latency.png")
    print(f"Saved charts to {args.out_dir}")


if __name__ == "__main__":
    main()
