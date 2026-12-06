"""Build a relation-focused subset from interfaze-ai/sob without inventing ground-truth labels."""

from collections import Counter
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset


RELATION_FIELD_PATTERNS: dict[str, tuple[str, ...]] = {
    "person_organization": ("company", "organization", "employer", "band_name", "team", "university"),
    "person_role": ("role", "title", "position", "occupation", "director", "actor_name", "actress_name"),
    "organization_location": ("location", "city", "country", "headquarters", "nationality"),
    "entity_date": ("date", "year", "birth_date", "birth_year", "release_year", "founded"),
    "entity_monetary": ("amount", "price", "revenue", "salary", "budget", "cost", "worth"),
}


def _collect_keys(obj: Any, keys: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(k.lower())
            _collect_keys(v, keys)
    elif isinstance(obj, list):
        for item in obj:
            _collect_keys(item, keys)


def detect_relation_categories(ground_truth: Any) -> list[str]:
    """Identify which relation-bearing field categories appear in a ground-truth JSON."""
    keys: set[str] = set()
    _collect_keys(ground_truth, keys)
    matched: list[str] = []
    for category, patterns in RELATION_FIELD_PATTERNS.items():
        if any(any(pat in k for pat in patterns) for k in keys):
            matched.append(category)
    return matched


def main() -> None:
    ds = load_dataset("interfaze-ai/sob")
    manifest_dir = Path("data/manifests")
    out_dir = Path("data/relation_subset")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"splits": {}}

    for split_name in ["train", "validation", "test"]:
        manifest_path = manifest_dir / f"sob_{split_name}_manifest.jsonl"
        allowed_ids = set()
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                allowed_ids.add(json.loads(line)["record_id"])

        cat_counts: Counter[str] = Counter()
        selected_records: list[dict[str, Any]] = []

        for row in ds[split_name]:
            if row["record_id"] not in allowed_ids:
                continue
            gt = json.loads(row["ground_truth"])
            cats = detect_relation_categories(gt)
            if not cats:
                continue
            for c in cats:
                cat_counts[c] += 1
            selected_records.append(
                {
                    "record_id": row["record_id"],
                    "source_id": row["source_id"],
                    "original_split": split_name,
                    "relation_categories": cats,
                    "annotation_provenance": "derived_from_sob_schema_fields",
                    "context": row["context"],
                    "question": row["question"],
                    "json_schema": row["json_schema"],
                    "ground_truth": row["ground_truth"],
                }
            )

        # Save lightweight manifest (without full contexts) to data/relation_subset/
        with open(out_dir / f"relation_{split_name}_manifest.jsonl", "w", encoding="utf-8") as f:
            for rec in selected_records:
                f.write(
                    json.dumps(
                        {
                            "record_id": rec["record_id"],
                            "source_id": rec["source_id"],
                            "original_split": rec["original_split"],
                            "relation_categories": rec["relation_categories"],
                            "annotation_provenance": rec["annotation_provenance"],
                        }
                    )
                    + "\n"
                )

        summary["splits"][split_name] = {
            "total_clean": len(allowed_ids),
            "relation_subset_size": len(selected_records),
            "category_counts": dict(cat_counts),
        }

    with open(out_dir / "relation_subset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
