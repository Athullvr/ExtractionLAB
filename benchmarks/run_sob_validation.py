"""Run Phase 3 baseline evaluation on cleaned SOB validation split."""

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
import torch

from evaluation.metrics import ExampleEvaluation, compute_metrics
from evaluation.relation_metrics import evaluate_leaf_entities
from src.config import load_config
from src.extractor import BaselineExtractor


def categorize_error(
    is_valid_json: bool,
    is_schema_valid: bool,
    expected: dict[str, Any],
    predicted: dict[str, Any] | None,
) -> list[str]:
    if not is_valid_json:
        return ["invalid_json"]
    errors: list[str] = []
    if not is_schema_valid:
        errors.append("schema_violation")
    if predicted is None:
        return errors or ["invalid_json"]

    exp_keys = set(expected.keys())
    pred_keys = set(predicted.keys())
    if exp_keys - pred_keys:
        errors.append("missing_fields")
    if pred_keys - exp_keys:
        errors.append("hallucinated_fields")

    for k in exp_keys & pred_keys:
        if expected[k] != predicted[k]:
            if any(t in k.lower() for t in ("date", "year", "amount", "price", "number")):
                errors.append("incorrect_date_or_number")
            else:
                errors.append("incorrect_entity_or_value")
    return sorted(set(errors))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--output", type=str, default="reports/phase3_validation_results.json")
    args = parser.parse_args()

    config = load_config("configs/baseline.yaml")
    manifest_ids: list[str] = []
    with open("data/manifests/sob_validation_manifest.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            manifest_ids.append(json.loads(line)["record_id"])
            if len(manifest_ids) >= args.limit:
                break

    target_set = set(manifest_ids)
    ds = load_dataset("interfaze-ai/sob", split="validation")
    examples = [r for r in ds if r["record_id"] in target_set][: args.limit]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    extractor = BaselineExtractor(config)
    evaluations: list[ExampleEvaluation] = []
    leaf_f1s: list[float] = []
    null_accs: list[float] = []
    error_counts: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    total_duration = 0.0

    for ex in examples:
        schema = json.loads(ex["json_schema"])
        expected = json.loads(ex["ground_truth"])
        res = extractor.extract(
            document=ex["context"],
            schema=schema,
            instruction=ex["question"],
        )
        total_duration += res.duration_seconds
        predicted = res.parsed_json if isinstance(res.parsed_json, dict) else None

        evaluations.append(
            ExampleEvaluation(
                example_id=ex["record_id"],
                is_valid_json=res.is_valid_json,
                is_schema_valid=res.is_schema_valid,
                duration_seconds=res.duration_seconds,
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                expected=expected,
                predicted=predicted,
            )
        )
        leaf_res = evaluate_leaf_entities(expected, predicted)
        leaf_f1s.append(leaf_res["f1"])
        null_accs.append(leaf_res["null_accuracy"])

        errs = categorize_error(res.is_valid_json, res.is_schema_valid, expected, predicted)
        for e in errs:
            error_counts[e] += 1
        if errs and len(failures) < 10:
            failures.append(
                {
                    "record_id": ex["record_id"],
                    "source_id": ex["source_id"],
                    "errors": errs,
                    "schema_error": res.schema_error,
                    "raw_response": res.raw_response[:500],
                    "expected": expected,
                }
            )

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else None
    )
    metrics = compute_metrics(evaluations, peak_vram_mb=peak_vram_mb)
    metrics["avg_leaf_entity_f1"] = round(sum(leaf_f1s) / max(1, len(leaf_f1s)), 4)
    metrics["avg_null_accuracy"] = round(sum(null_accs) / max(1, len(null_accs)), 4)
    metrics["throughput_req_per_sec"] = round(len(examples) / max(1e-6, total_duration), 4)
    metrics["error_counts"] = dict(error_counts)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "record_ids": [ex["record_id"] for ex in examples],
                "metrics": metrics,
                "sample_failures": failures,
            },
            f,
            indent=2,
        )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
