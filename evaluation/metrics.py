"""Baseline evaluation metrics for structured extraction."""

from dataclasses import dataclass
from typing import Any


@dataclass
class ExampleEvaluation:
    example_id: str
    is_valid_json: bool
    is_schema_valid: bool
    duration_seconds: float
    input_tokens: int
    output_tokens: int
    expected: dict[str, Any]
    predicted: dict[str, Any] | None


def _percentile(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def compute_metrics(
    evaluations: list[ExampleEvaluation], peak_vram_mb: float | None = None
) -> dict[str, Any]:
    """Compute aggregate and per-field metrics from extraction evaluations."""
    n = len(evaluations)
    if n == 0:
        return {"count": 0}

    valid_json_count = sum(1 for e in evaluations if e.is_valid_json)
    schema_valid_count = sum(1 for e in evaluations if e.is_schema_valid)

    exact_matches = 0
    field_correct: dict[str, int] = {}
    field_total: dict[str, int] = {}

    for e in evaluations:
        if e.predicted is not None and e.predicted == e.expected:
            exact_matches += 1
        for field, expected_val in e.expected.items():
            field_total[field] = field_total.get(field, 0) + 1
            if e.predicted is not None and e.predicted.get(field) == expected_val:
                field_correct[field] = field_correct.get(field, 0) + 1

    per_field_accuracy = {
        field: field_correct.get(field, 0) / total
        for field, total in field_total.items()
    }

    latencies = sorted(e.duration_seconds for e in evaluations)
    avg_latency = sum(latencies) / n
    p50_latency = _percentile(latencies, 50.0)
    p95_latency = _percentile(latencies, 95.0) if n >= 2 else None

    avg_input_tokens = sum(e.input_tokens for e in evaluations) / n
    avg_output_tokens = sum(e.output_tokens for e in evaluations) / n

    return {
        "count": n,
        "json_validity_rate": valid_json_count / n,
        "schema_compliance_rate": schema_valid_count / n,
        "exact_match_accuracy": exact_matches / n,
        "per_field_accuracy": per_field_accuracy,
        "avg_latency_seconds": avg_latency,
        "p50_latency_seconds": p50_latency,
        "p95_latency_seconds": p95_latency,
        "avg_input_tokens": avg_input_tokens,
        "avg_output_tokens": avg_output_tokens,
        "peak_vram_mb": peak_vram_mb,
    }
