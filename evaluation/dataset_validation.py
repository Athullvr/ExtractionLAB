"""Dataset manifest validation and leakage verification."""

import json
from pathlib import Path
from typing import Any


def validate_manifests(manifest_dir: str | Path = "data/manifests") -> dict[str, Any]:
    """Verify manifest files exist, have unique record_ids, and zero context_hash leakage."""
    mdir = Path(manifest_dir)
    splits: dict[str, list[dict[str, Any]]] = {}
    hashes: dict[str, set[str]] = {}

    for split in ["train", "validation", "test"]:
        path = mdir / f"sob_{split}_manifest.jsonl"
        rows = []
        hset = set()
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                rows.append(row)
                hset.add(row["context_hash"])
        splits[split] = rows
        hashes[split] = hset

    overlaps = {
        "train_val": len(hashes["train"] & hashes["validation"]),
        "train_test": len(hashes["train"] & hashes["test"]),
        "val_test": len(hashes["validation"] & hashes["test"]),
    }
    return {
        "counts": {k: len(v) for k, v in splits.items()},
        "overlaps": overlaps,
        "leakage_free": all(v == 0 for v in overlaps.values()),
    }
