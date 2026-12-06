"""Profile the official interfaze-ai/sob dataset."""

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer


def _has_nested(obj: Any) -> bool:
    if isinstance(obj, dict):
        return any(isinstance(v, (dict, list)) for v in obj.values())
    if isinstance(obj, list):
        return any(isinstance(v, (dict, list)) for v in obj)
    return False


def _count_nulls(obj: Any) -> tuple[int, int]:
    """Return (null_count, total_leaf_count)."""
    if isinstance(obj, dict):
        n, t = 0, 0
        for v in obj.values():
            cn, ct = _count_nulls(v)
            n += cn
            t += ct
        return n, t
    if isinstance(obj, list):
        n, t = 0, 0
        for v in obj:
            cn, ct = _count_nulls(v)
            n += cn
            t += ct
        return n, t
    return (1 if obj is None else 0), 1


def _percentile(sorted_vals: list[int], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def main() -> None:
    ds = load_dataset("interfaze-ai/sob")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

    profile: dict[str, Any] = {"dataset": "interfaze-ai/sob", "splits": {}}
    split_doc_hashes: dict[str, set[str]] = {}

    for split_name in ["train", "validation", "test"]:
        split = ds[split_name]
        doc_lens: list[int] = []
        tok_lens: list[int] = []
        schema_complexities: Counter[str] = Counter()
        question_types: Counter[str] = Counter()
        top_fields: Counter[str] = Counter()
        nested_count = 0
        invalid_json_count = 0
        null_leaves = 0
        total_leaves = 0
        hashes: set[str] = set()
        dup_within_split = 0

        for row in split:
            ctx = row.get("context") or ""
            doc_lens.append(len(ctx))
            h = hashlib.sha256(ctx.strip().encode("utf-8")).hexdigest()
            if h in hashes:
                dup_within_split += 1
            hashes.add(h)

            schema_complexities[str(row.get("schema_complexity"))] += 1
            question_types[str(row.get("question_type"))] += 1

            gt_raw = row.get("ground_truth")
            try:
                gt = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
                if isinstance(gt, dict):
                    for k in gt.keys():
                        top_fields[k] += 1
                if _has_nested(gt):
                    nested_count += 1
                cn, ct = _count_nulls(gt)
                null_leaves += cn
                total_leaves += ct
            except Exception:
                invalid_json_count += 1

        # Sample up to 500 docs for token length distribution to keep profiling fast
        sample_docs = [split[i]["context"] or "" for i in range(min(500, len(split)))]
        for d in sample_docs:
            tok_lens.append(len(tokenizer.encode(d, add_special_tokens=False)))

        doc_lens.sort()
        tok_lens.sort()
        split_doc_hashes[split_name] = hashes

        profile["splits"][split_name] = {
            "num_examples": len(split),
            "unique_contexts": len(hashes),
            "duplicate_contexts_within_split": dup_within_split,
            "invalid_ground_truth_json": invalid_json_count,
            "nested_object_rate": round(nested_count / max(1, len(split)), 4),
            "null_leaf_rate": round(null_leaves / max(1, total_leaves), 4),
            "doc_char_length": {
                "min": doc_lens[0],
                "p50": _percentile(doc_lens, 50),
                "p95": _percentile(doc_lens, 95),
                "max": doc_lens[-1],
            },
            "doc_token_length_sample500": {
                "min": tok_lens[0],
                "p50": _percentile(tok_lens, 50),
                "p95": _percentile(tok_lens, 95),
                "max": tok_lens[-1],
            },
            "schema_complexity": dict(schema_complexities),
            "question_type": dict(question_types),
            "top_20_fields": dict(top_fields.most_common(20)),
        }

    profile["cross_split_context_overlap"] = {
        "train_val": len(split_doc_hashes["train"] & split_doc_hashes["validation"]),
        "train_test": len(split_doc_hashes["train"] & split_doc_hashes["test"]),
        "val_test": len(split_doc_hashes["validation"] & split_doc_hashes["test"]),
    }

    out_path = Path("reports/sob_profile.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
