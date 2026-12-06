"""Automated tests for Phase 2 SOB dataset, relation metrics, and long-context suite."""

from pathlib import Path

from data.build_relation_subset import detect_relation_categories
from data.long_context_suite import build_long_context_suite
from evaluation.dataset_validation import validate_manifests
from evaluation.relation_metrics import (
    evaluate_leaf_entities,
    evaluate_relations,
    normalize_value,
)


def test_normalize_value() -> None:
    assert normalize_value("  Hello   World ") == "Hello World"
    assert normalize_value(42) == 42.0
    assert normalize_value(None) is None


def test_evaluate_leaf_entities_and_nulls() -> None:
    exp = {"person": "Alice", "phone": None, "meta": {"year": 2024}}
    pred = {"person": "Alice", "phone": None, "meta": {"year": 2024.0}}
    res = evaluate_leaf_entities(exp, pred)
    assert res["f1"] == 1.0
    assert res["null_accuracy"] == 1.0


def test_evaluate_relations() -> None:
    exp = [("Alice", "works_at", "Acme Corp"), ("Bob", "role", "CTO")]
    pred = [("alice", "works_at", "Acme   Corp")]
    res = evaluate_relations(exp, pred)
    assert res["precision"] == 1.0
    assert res["recall"] == 0.5


def test_evaluate_relations_negative_cases() -> None:
    exp = [("Alice", "works_at", "Acme Corp")]
    # Incorrect entity association
    assert evaluate_relations(exp, [("Bob", "works_at", "Acme Corp")])["f1"] == 0.0
    # Incorrect predicate
    assert evaluate_relations(exp, [("Alice", "founded", "Acme Corp")])["f1"] == 0.0
    # Missing relation
    assert evaluate_relations(exp, [])["recall"] == 0.0
    # Spurious relation
    res_spurious = evaluate_relations(
        exp, [("Alice", "works_at", "Acme Corp"), ("Alice", "lives_in", "NYC")]
    )
    assert res_spurious["precision"] == 0.5
    assert res_spurious["recall"] == 1.0


def test_detect_relation_categories() -> None:
    gt = {"person_name": "X", "company_name": "Y", "release_year": 2020}
    cats = detect_relation_categories(gt)
    assert "person_organization" in cats
    assert "entity_date" in cats


def test_manifests_leakage_free() -> None:
    res = validate_manifests("data/manifests")
    assert res["leakage_free"] is True
    assert res["counts"]["test"] == 5000


def test_long_context_suite_generation(tmp_path: Path) -> None:
    out = tmp_path / "lc.json"
    cases = build_long_context_suite(context_lengths=[500], out_path=out)
    assert len(cases) == 5
    assert all(c["synthetic"] is True for c in cases)
