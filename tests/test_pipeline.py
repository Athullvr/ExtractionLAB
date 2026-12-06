"""Automated tests for ExtractionLab Phase 1."""

from pathlib import Path

from evaluation.metrics import ExampleEvaluation, compute_metrics
from src.config import load_config
from src.extractor import parse_and_validate


SAMPLE_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "email": {"type": ["string", "null"]},
    },
    "required": ["name", "email"],
    "additionalProperties": False,
}


def test_config_loading(tmp_path: Path) -> None:
    cfg_file = tmp_path / "test_cfg.yaml"
    cfg_file.write_text(
        'model:\n  name: "Qwen/Qwen2.5-1.5B-Instruct"\n  dtype: "float16"\n  max_new_tokens: 256\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg.dtype == "float16"
    assert cfg.max_new_tokens == 256
    assert cfg.do_sample is False


def test_parse_valid_json_and_schema() -> None:
    raw = '{"name": "Alice", "email": "alice@example.com"}'
    parsed, is_json, is_schema, err = parse_and_validate(raw, SAMPLE_SCHEMA)
    assert is_json is True
    assert is_schema is True
    assert err is None
    assert parsed == {"name": "Alice", "email": "alice@example.com"}


def test_parse_missing_field_fails_schema() -> None:
    raw = '{"name": "Alice"}'
    parsed, is_json, is_schema, err = parse_and_validate(raw, SAMPLE_SCHEMA)
    assert is_json is True
    assert is_schema is False
    assert err is not None and "ValidationError" in err
    assert parsed == {"name": "Alice"}


def test_parse_invalid_json_output() -> None:
    raw = 'Here is the JSON: {"name": "Alice"'
    parsed, is_json, is_schema, err = parse_and_validate(raw, SAMPLE_SCHEMA)
    assert is_json is False
    assert is_schema is False
    assert parsed is None
    assert err is not None and "JSONDecodeError" in err


def test_compute_metrics() -> None:
    evals = [
        ExampleEvaluation(
            example_id="1",
            is_valid_json=True,
            is_schema_valid=True,
            duration_seconds=1.0,
            input_tokens=100,
            output_tokens=20,
            expected={"a": 1, "b": "x"},
            predicted={"a": 1, "b": "x"},
        ),
        ExampleEvaluation(
            example_id="2",
            is_valid_json=True,
            is_schema_valid=False,
            duration_seconds=3.0,
            input_tokens=200,
            output_tokens=40,
            expected={"a": 2, "b": "y"},
            predicted={"a": 2, "b": "wrong"},
        ),
    ]
    m = compute_metrics(evals, peak_vram_mb=3200.5)
    assert m["count"] == 2
    assert m["json_validity_rate"] == 1.0
    assert m["schema_compliance_rate"] == 0.5
    assert m["exact_match_accuracy"] == 0.5
    assert m["per_field_accuracy"]["a"] == 1.0
    assert m["per_field_accuracy"]["b"] == 0.5
    assert m["avg_latency_seconds"] == 2.0
    assert m["p50_latency_seconds"] == 2.0
    assert m["p95_latency_seconds"] == 2.9
    assert m["avg_input_tokens"] == 150.0
    assert m["avg_output_tokens"] == 30.0
    assert m["peak_vram_mb"] == 3200.5
