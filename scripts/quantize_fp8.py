"""Quantize merged BF16 Qwen2.5-7B weights to FP8 (W8A8) via llmcompressor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize merged model to FP8.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-samples", type=int, default=128)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(str(args.model_dir), torch_dtype="auto", device_map="auto")

    rows = []
    with args.val_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows.append({"text": tokenizer.apply_chat_template(row["messages"], tokenize=False)})
            if len(rows) >= args.n_samples:
                break

    calib_ds = Dataset.from_list(rows)
    recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])

    oneshot(
        model=model,
        dataset=calib_ds,
        recipe=recipe,
        max_seq_length=1024,
        num_calibration_samples=args.n_samples,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir), save_compressed=True)
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved FP8 model to {args.output_dir}")


if __name__ == "__main__":
    main()
