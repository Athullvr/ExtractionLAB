"""Phase 3D SGLang KV-Cache and Prefix Caching Evaluation (Cold vs Warm at C=4)."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

from benchmarks.run_sglang_concurrency import run_level
from src.extractor import build_messages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["radix_enabled", "radix_disabled"], required=True)
    args = parser.parse_args()

    baseline = json.loads(Path("reports/phase3_5_baseline_100.json").read_text(encoding="utf-8"))
    record_ids: list[str] = baseline["record_ids"]
    fp = hashlib.sha256("\n".join(record_ids).encode("utf-8")).hexdigest()[:16]
    assert fp == "7717feca87d04caf"

    ds_val = load_dataset("interfaze-ai/sob", split="validation")
    by_id = {r["record_id"]: r for r in ds_val}
    examples = [by_id[rid] for rid in record_ids]

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    prompts: list[tuple[list[dict[str, str]], int]] = []
    for ex in examples:
        msgs = build_messages(ex["context"], json.loads(ex["json_schema"]), ex["question"])
        p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        in_tok = len(tokenizer.encode(p_str, add_special_tokens=False))
        prompts.append((msgs, in_tok))

    cold = run_level(4, prompts, tokenizer)
    cold["pass"] = "cold"
    warm = run_level(4, prompts, tokenizer)
    warm["pass"] = "warm"

    out_path = Path("reports/sglang_prefix_cache_benchmark.json")
    data: dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.exists()
        else {"eval_set_fingerprint": fp, "modes": {}}
    )
    data["modes"][args.mode] = {"cold": cold, "warm": warm}
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps({args.mode: {"cold": cold, "warm": warm}}, indent=2))


if __name__ == "__main__":
    main()
