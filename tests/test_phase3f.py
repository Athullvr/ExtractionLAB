"""Unit tests for Phase 3F Prometheus metric parsing."""

from benchmarks.run_sglang_kv_pressure import parse_prometheus_metrics


def test_parse_prometheus_metrics() -> None:
    sample = """# HELP sglang:token_usage Token usage
# TYPE sglang:token_usage gauge
sglang:token_usage{model_name="Qwen/Qwen2.5-1.5B-Instruct"} 0.42
sglang:num_running_reqs{model_name="Qwen/Qwen2.5-1.5B-Instruct"} 4.0
sglang:num_waiting_reqs{model_name="Qwen/Qwen2.5-1.5B-Instruct"} 1.0
"""
    parsed = parse_prometheus_metrics(sample)
    assert parsed["sglang:token_usage"] == 0.42
    assert parsed["sglang:num_running_reqs"] == 4.0
    assert parsed["sglang:num_waiting_reqs"] == 1.0
