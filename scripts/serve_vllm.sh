#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/serve_vllm.sh <model_path> [quantization: none|fp8|awq_marlin] [gpu_mem_util: 0.90] [prefix_cache: true|false] [port: 8000]
MODEL_PATH="${1:?Provide path to merged or quantized model}"
QUANT="${2:-none}"
GPU_MEM_UTIL="${3:-0.90}"
PREFIX_CACHE="${4:-true}"
PORT="${5:-8000}"

ARGS=(
  --model "$MODEL_PATH"
  --served-model-name "qwen2.5-7b-sft-dpo"
  --port "$PORT"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-model-len 2048
)

if [[ "$QUANT" != "none" ]]; then
  ARGS+=(--quantization "$QUANT")
fi

if [[ "$PREFIX_CACHE" == "true" ]]; then
  ARGS+=(--enable-prefix-caching)
fi

echo "Starting vLLM server on port $PORT (quant=$QUANT, gpu_mem_util=$GPU_MEM_UTIL, prefix_caching=$PREFIX_CACHE)"
exec vllm serve "${ARGS[@]}"
