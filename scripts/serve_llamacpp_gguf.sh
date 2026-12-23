#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/serve_llamacpp_gguf.sh <path_to_q4_k_m.gguf> [n_parallel: 16] [port: 8002]
GGUF_PATH="${1:?Provide path to GGUF Q4_K_M model file}"
N_PARALLEL="${2:-16}"
PORT="${3:-8002}"

echo "Starting llama.cpp server on port $PORT (gguf=$GGUF_PATH, parallel=$N_PARALLEL)"
exec llama-server \
  -m "$GGUF_PATH" \
  --alias "qwen2.5-7b-sft-dpo" \
  --port "$PORT" \
  -ngl 99 \
  -c 4096 \
  -np "$N_PARALLEL" \
  --flash-attn
