#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/serve_sglang.sh <model_path> [quantization: none|fp8|awq] [mem_fraction: 0.90] [radix_cache: true|false] [port: 8001]
MODEL_PATH="${1:?Provide path to merged or quantized model}"
QUANT="${2:-none}"
MEM_FRACTION="${3:-0.90}"
RADIX_CACHE="${4:-true}"
PORT="${5:-8001}"

ARGS=(
  --model-path "$MODEL_PATH"
  --served-model-name "qwen2.5-7b-sft-dpo"
  --port "$PORT"
  --mem-fraction-static "$MEM_FRACTION"
  --context-length 2048
)

if [[ "$QUANT" != "none" ]]; then
  ARGS+=(--quantization "$QUANT")
fi

if [[ "$RADIX_CACHE" == "false" ]]; then
  ARGS+=(--disable-radix-cache)
fi

echo "Starting SGLang server on port $PORT (quant=$QUANT, mem_fraction=$MEM_FRACTION, radix_cache=$RADIX_CACHE)"
exec python3 -m sglang.launch_server "${ARGS[@]}"
