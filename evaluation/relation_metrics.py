"""Relation, entity, and normalization-aware evaluation metrics."""

import re
from typing import Any


def normalize_value(val: Any) -> Any:
    """Normalize leaf values for fair comparison without collapsing meaningful distinctions.

    - Strings: collapse internal whitespace and strip leading/trailing whitespace.
    - Numbers (int/float): normalize to float if numeric.
    - Dates: preserve ISO YYYY-MM-DD; strip surrounding whitespace.
    - None/bool: preserved as-is.
    """
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        return re.sub(r"\s+", " ", val.strip())
    return val


def _flatten_leaves(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dict/list into dotted path -> normalized leaf value."""
    leaves: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            leaves.update(_flatten_leaves(v, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            path = f"{prefix}[{idx}]"
            leaves.update(_flatten_leaves(item, path))
    else:
        leaves[prefix] = normalize_value(obj)
    return leaves


def compute_prf1(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_leaf_entities(
    expected: dict[str, Any], predicted: dict[str, Any] | None
) -> dict[str, Any]:
    """Compute entity/field-level P/R/F1 and null-value correctness."""
    exp_leaves = _flatten_leaves(expected)
    pred_leaves = _flatten_leaves(predicted) if predicted is not None else {}

    exp_items = set(exp_leaves.items())
    pred_items = set(pred_leaves.items())

    tp = len(exp_items & pred_items)
    fp = len(pred_items - exp_items)
    fn = len(exp_items - pred_items)

    null_expected = {k for k, v in exp_leaves.items() if v is None}
    null_correct = sum(
        1 for k in null_expected if k in pred_leaves and pred_leaves[k] is None
    )

    return {
        **compute_prf1(tp, fp, fn),
        "null_expected": len(null_expected),
        "null_correct": null_correct,
        "null_accuracy": (null_correct / len(null_expected)) if null_expected else 1.0,
    }


def evaluate_relations(
    expected_triples: list[tuple[str, str, str]],
    predicted_triples: list[tuple[str, str, str]],
) -> dict[str, float]:
    """Compute precision, recall, and F1 over normalized (subject, relation, object) triples."""
    exp_set = {
        (normalize_value(s).lower(), normalize_value(r).lower(), normalize_value(o).lower())
        for s, r, o in expected_triples
    }
    pred_set = {
        (normalize_value(s).lower(), normalize_value(r).lower(), normalize_value(o).lower())
        for s, r, o in predicted_triples
    }
    tp = len(exp_set & pred_set)
    fp = len(pred_set - exp_set)
    fn = len(exp_set - pred_set)
    return compute_prf1(tp, fp, fn)
