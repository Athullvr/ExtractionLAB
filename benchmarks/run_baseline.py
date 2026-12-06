"""Run baseline structured extraction evaluation on Qwen/Qwen2.5-1.5B-Instruct."""

import json
from pathlib import Path

import torch

from evaluation.metrics import ExampleEvaluation, compute_metrics
from src.config import load_config
from src.extractor import BaselineExtractor


def main() -> None:
    config_path = Path("configs/baseline.yaml")
    examples_path = Path("data/baseline_examples.json")
    report_path = Path("reports/baseline_results.json")

    config = load_config(config_path)
    with open(examples_path, "r", encoding="utf-8") as f:
        examples = json.load(f)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    extractor = BaselineExtractor(config)

    evaluations: list[ExampleEvaluation] = []
    detailed_results = []

    for ex in examples:
        res = extractor.extract(
            document=ex["document"],
            schema=ex["schema"],
            instruction=ex["instruction"],
        )
        predicted = res.parsed_json if isinstance(res.parsed_json, dict) else None
        evaluations.append(
            ExampleEvaluation(
                example_id=ex["id"],
                is_valid_json=res.is_valid_json,
                is_schema_valid=res.is_schema_valid,
                duration_seconds=res.duration_seconds,
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                expected=ex["expected"],
                predicted=predicted,
            )
        )
        detailed_results.append(
            {
                "id": ex["id"],
                "category": ex["category"],
                "raw_response": res.raw_response,
                "parsed_json": res.parsed_json,
                "is_valid_json": res.is_valid_json,
                "is_schema_valid": res.is_schema_valid,
                "schema_error": res.schema_error,
                "duration_seconds": round(res.duration_seconds, 4),
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "expected": ex["expected"],
            }
        )

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else None
    )
    metrics = compute_metrics(evaluations, peak_vram_mb=peak_vram_mb)

    report = {
        "model": config.name,
        "dtype": config.dtype,
        "metrics": metrics,
        "results": detailed_results,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
