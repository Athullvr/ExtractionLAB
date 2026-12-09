"""Phase 3E SGLang Heterogeneous Workload Benchmark (Short, Medium, Long, Mixed at C=4)."""

import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

from benchmarks.run_sglang_concurrency import _send_one, run_level
from src.extractor import build_messages


SHORT_MAX = 1499
MEDIUM_MIN = 1500
MEDIUM_MAX = 2100
LONG_MIN = 2101
MAX_INPUT_TOKENS = 4096  # fits within context_length=4608 with max_tokens=512


def classify_bucket(input_tokens: int) -> str | None:
    if input_tokens <= SHORT_MAX:
        return "short"
    if MEDIUM_MIN <= input_tokens <= MEDIUM_MAX:
        return "medium"
    if LONG_MIN <= input_tokens <= MAX_INPUT_TOKENS:
        return "long"
    return None


def interleave_mixed(
    short_items: list[dict[str, Any]],
    medium_items: list[dict[str, Any]],
    long_items: list[dict[str, Any]],
    total: int = 100,
) -> list[dict[str, Any]]:
    """Deterministically interleave short, medium, and long items (round-robin)."""
    mixed: list[dict[str, Any]] = []
    idx = 0
    while len(mixed) < total:
        for pool in (short_items, medium_items, long_items):
            if idx < len(pool) and len(mixed) < total:
                mixed.append(pool[idx])
        idx += 1
        if idx >= max(len(short_items), len(medium_items), len(long_items)):
            break
    return mixed


def build_heterogeneous_workloads(
    records: list[dict[str, Any]], per_bucket: int = 100
) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {"short": [], "medium": [], "long": []}
    for r in records:
        b = classify_bucket(r["in_tok"])
        if b is not None and len(buckets[b]) < per_bucket:
            buckets[b].append({**r, "bucket": b})
    mixed = interleave_mixed(buckets["short"], buckets["medium"], buckets["long"], total=per_bucket)
    return {**buckets, "mixed": mixed}


def main() -> None:
    val_ids = {
        json.loads(line)["record_id"]
        for line in Path("data/manifests/sob_validation_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    }
    ds = load_dataset("interfaze-ai/sob", split="validation")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

    records: list[dict[str, Any]] = []
    for r in ds:
        if r["record_id"] not in val_ids:
            continue
        msgs = build_messages(r["context"], json.loads(r["json_schema"]), r["question"])
        p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        in_tok = len(tokenizer.encode(p_str, add_special_tokens=False))
        records.append({"record_id": r["record_id"], "msgs": msgs, "in_tok": in_tok})

    workloads = build_heterogeneous_workloads(records, per_bucket=100)

    # 5 warm-up requests (excluded)
    for item in workloads["medium"][:5]:
        _send_one(item["msgs"], item["in_tok"], tokenizer)

    results: dict[str, Any] = {}
    for name in ["short", "medium", "long", "mixed"]:
        items = workloads[name]
        prompts = [(it["msgs"], it["in_tok"]) for it in items]
        fp = hashlib.sha256("\n".join(it["record_id"] for it in items).encode("utf-8")).hexdigest()[:16]
        metrics = run_level(4, prompts, tokenizer)
        metrics["workload"] = name
        metrics["fingerprint"] = fp
        metrics["mean_input_tokens"] = round(sum(it["in_tok"] for it in items) / len(items), 2)
        results[name] = {
            "metrics": metrics,
            "record_ids": [it["record_id"] for it in items],
        }
        print(f"Workload {name}:", json.dumps(metrics, indent=2))

    Path("reports/sglang_heterogeneous_benchmark.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
