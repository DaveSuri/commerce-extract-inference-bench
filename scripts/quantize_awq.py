"""Quantize merged BF16 Qwen2.5-7B weights to 4-bit AWQ using domain calibration data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer


def load_calibration_texts(val_jsonl: Path, tokenizer: AutoTokenizer, n_samples: int = 128) -> list[str]:
    texts: list[str] = []
    with val_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts.append(tokenizer.apply_chat_template(row["messages"], tokenize=False))
            if len(texts) >= n_samples:
                break
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize merged model to AWQ 4-bit.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-samples", type=int, default=128)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    model = AutoAWQForCausalLM.from_pretrained(str(args.model_dir), safetensors=True, device_map="auto")

    calib_data = load_calibration_texts(args.val_jsonl, tokenizer, n_samples=args.n_samples)
    quant_config = {"zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM"}

    model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_quantized(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved AWQ 4-bit model to {args.output_dir}")


if __name__ == "__main__":
    main()
