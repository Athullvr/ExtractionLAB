"""Prepare reproducible, leakage-free train/validation/test manifests for interfaze-ai/sob."""

import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset


SEED = 42


def _ctx_hash(text: str | None) -> str:
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()


def main() -> None:
    ds = load_dataset("interfaze-ai/sob")
    out_dir = Path("data/manifests")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Preserve official test split untouched
    test_hashes = {_ctx_hash(r.get("context")) for r in ds["test"]}

    val_rows: list[dict[str, Any]] = []
    val_hashes: set[str] = set()
    val_dropped_test_leak = 0
    val_dropped_dup = 0

    for r in ds["validation"]:
        h = _ctx_hash(r.get("context"))
        if h in test_hashes:
            val_dropped_test_leak += 1
            continue
        if h in val_hashes:
            val_dropped_dup += 1
            continue
        val_hashes.add(h)
        val_rows.append(
            {
                "record_id": r["record_id"],
                "source_id": r["source_id"],
                "split": "validation",
                "context_hash": h,
                "question_type": r["question_type"],
                "schema_complexity": r["schema_complexity"],
            }
        )

    train_rows: list[dict[str, Any]] = []
    train_hashes: set[str] = set()
    train_dropped_test_leak = 0
    train_dropped_val_leak = 0
    train_dropped_dup = 0

    for r in ds["train"]:
        h = _ctx_hash(r.get("context"))
        if h in test_hashes:
            train_dropped_test_leak += 1
            continue
        if h in val_hashes:
            train_dropped_val_leak += 1
            continue
        if h in train_hashes:
            train_dropped_dup += 1
            continue
        train_hashes.add(h)
        train_rows.append(
            {
                "record_id": r["record_id"],
                "source_id": r["source_id"],
                "split": "train",
                "context_hash": h,
                "question_type": r["question_type"],
                "schema_complexity": r["schema_complexity"],
            }
        )

    test_rows = [
        {
            "record_id": r["record_id"],
            "source_id": r["source_id"],
            "split": "test",
            "context_hash": _ctx_hash(r.get("context")),
            "question_type": r["question_type"],
            "schema_complexity": r["schema_complexity"],
        }
        for r in ds["test"]
    ]

    for name, rows in [("train", train_rows), ("validation", val_rows), ("test", test_rows)]:
        with open(out_dir / f"sob_{name}_manifest.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    summary = {
        "seed": SEED,
        "source_dataset": "interfaze-ai/sob",
        "counts": {
            "train_original": len(ds["train"]),
            "train_clean": len(train_rows),
            "validation_original": len(ds["validation"]),
            "validation_clean": len(val_rows),
            "test_official": len(test_rows),
        },
        "filtering": {
            "val_dropped_test_leak": val_dropped_test_leak,
            "val_dropped_dup": val_dropped_dup,
            "train_dropped_test_leak": train_dropped_test_leak,
            "train_dropped_val_leak": train_dropped_val_leak,
            "train_dropped_dup": train_dropped_dup,
        },
        "leakage_check": {
            "train_val_overlap": len(train_hashes & val_hashes),
            "train_test_overlap": len(train_hashes & test_hashes),
            "val_test_overlap": len(val_hashes & test_hashes),
        },
    }
    with open(out_dir / "sob_manifest_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
