"""Verify training-data readiness for cleaned SOB train manifest."""

import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

from src.extractor import build_messages


def _percentile(sorted_vals: list[int], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def check_training_readiness(sample_limit: int = 1000) -> dict[str, Any]:
    train_ids: set[str] = set()
    with open("data/manifests/sob_train_manifest.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            train_ids.add(json.loads(line)["record_id"])

    val_ids: set[str] = set()
    with open("data/manifests/sob_validation_manifest.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            val_ids.add(json.loads(line)["record_id"])

    test_ids: set[str] = set()
    with open("data/manifests/sob_test_manifest.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            test_ids.add(json.loads(line)["record_id"])

    ds = load_dataset("interfaze-ai/sob", split="train")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

    invalid_targets = 0
    invalid_schemas = 0
    token_lengths: list[int] = []

    checked = 0
    for row in ds:
        if row["record_id"] not in train_ids:
            continue
        try:
            json.loads(row["ground_truth"])
        except Exception:
            invalid_targets += 1
        try:
            json.loads(row["json_schema"])
        except Exception:
            invalid_schemas += 1

        if checked < sample_limit:
            schema = json.loads(row["json_schema"])
            msgs = build_messages(row["context"], schema, row["question"])
            msgs.append({"role": "assistant", "content": row["ground_truth"]})
            text = tokenizer.apply_chat_template(msgs, tokenize=False)
            toks = tokenizer.encode(text, add_special_tokens=False)
            token_lengths.append(len(toks))
            checked += 1

    token_lengths.sort()
    exceed_2048 = sum(1 for t in token_lengths if t > 2048) / max(1, len(token_lengths))
    exceed_3072 = sum(1 for t in token_lengths if t > 3072) / max(1, len(token_lengths))
    exceed_4096 = sum(1 for t in token_lengths if t > 4096) / max(1, len(token_lengths))

    return {
        "train_manifest_count": len(train_ids),
        "overlap_with_val_ids": len(train_ids & val_ids),
        "overlap_with_test_ids": len(train_ids & test_ids),
        "invalid_targets": invalid_targets,
        "invalid_schemas": invalid_schemas,
        "token_length_sample_size": len(token_lengths),
        "token_length_stats": {
            "min": token_lengths[0],
            "p50": _percentile(token_lengths, 50),
            "p95": _percentile(token_lengths, 95),
            "max": token_lengths[-1],
        },
        "pct_exceeding_2048": round(exceed_2048 * 100, 2),
        "pct_exceeding_3072": round(exceed_3072 * 100, 2),
        "pct_exceeding_4096": round(exceed_4096 * 100, 2),
    }


if __name__ == "__main__":
    res = check_training_readiness()
    Path("reports").mkdir(parents=True, exist_ok=True)
    with open("reports/training_readiness.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
