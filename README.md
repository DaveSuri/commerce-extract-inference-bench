# commerce-extract-inference-bench

Reproducible LLM serving, quantization, and latency/throughput benchmarking suite for the fine-tuned **Qwen2.5-7B-Instruct** commerce extraction model from `commerce-extract-llm-finetune`.

---

## What This Repository Demonstrates

1. **Multi-Engine Serving (`scripts/`)**
   - **vLLM** (`PagedAttention`, `--enable-prefix-caching`, `--gpu-memory-utilization`)
   - **SGLang** (`RadixAttention` automatic prefix caching for shared system prompts + JSON schemas)
   - **llama.cpp** (`llama-server` for GGUF `Q4_K_M`)
2. **Quantization Matrix (`scripts/quantize_awq.py`, `scripts/quantize_fp8.py`)**
   - Compares **BF16** vs. **FP8 (W8A8)** vs. **AWQ (4-bit GEMM/Marlin)** vs. **GGUF (Q4_K_M)**.
3. **Async Streaming Load Generator (`src/bench/load_gen.py`)**
   - `aiohttp` SSE client measuring **TTFT (P50, P95, P99)**, **ITL / TPOT (P50, P95)**, **Output TPS**, **Requests/sec**, and **Error/OOM rate** across concurrency `1, 8, 32, 64`.
4. **KV-Cache Tuning & Pareto Plotting (`src/bench/plot_results.py`)**
   - Sweeps `--gpu-memory-utilization` (`0.80` vs `0.92`) and prefix caching (`on` vs `off`).
   - Plots the **Quality vs. Throughput Pareto Curve** combining Repo 1's accuracy with measured serving throughput.

---

## Quickstart

### 0. Launch Interactive Benchmark & Pareto Web UI
```bash
python -m src.ui.app --port 7861
```
Includes an interactive **Quantization Matrix Runner**, **Quality-vs-Throughput Pareto SVG Chart**, and **Concurrency Scaling Dashboard**.

### 1. Install Dependencies
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# On a CUDA GPU machine for serving & quantization:
pip install -e ".[serve]"
```

### 2. Quantize Merged Model (FP8 & AWQ 4-bit)
```bash
python scripts/quantize_fp8.py \
  --model-dir ../commerce-extract-llm-finetune/outputs/qwen25-7b-merged-bf16 \
  --val-jsonl ../commerce-extract-llm-finetune/data/processed/val.jsonl \
  --output-dir models/qwen25-7b-fp8

python scripts/quantize_awq.py \
  --model-dir ../commerce-extract-llm-finetune/outputs/qwen25-7b-merged-bf16 \
  --val-jsonl ../commerce-extract-llm-finetune/data/processed/val.jsonl \
  --output-dir models/qwen25-7b-awq
```

### 3. Launch Serving Engines
```bash
# vLLM (BF16 / FP8 / AWQ)
./scripts/serve_vllm.sh models/qwen25-7b-fp8 fp8 0.92 true 8000

# SGLang (RadixAttention)
./scripts/serve_sglang.sh models/qwen25-7b-fp8 fp8 0.92 true 8001

# llama.cpp (GGUF Q4_K_M)
./scripts/serve_llamacpp_gguf.sh models/qwen25-7b-q4_k_m.gguf 32 8002
```

### 4. Run Load Tests & Generate Pareto Charts
```bash
# Live vLLM benchmark
python -m src.bench.load_gen \
  --base-url http://localhost:8000/v1 \
  --engine vllm \
  --quantization fp8 \
  --concurrency 1 8 32 64 \
  --num-requests 128 \
  --prefix-caching \
  --output-json results/vllm_fp8.json

# Generate Concurrency & Quality-vs-Latency Pareto Charts
python -m src.bench.plot_results \
  --bench-json results/vllm_fp8.json \
  --out-dir results/charts
```
