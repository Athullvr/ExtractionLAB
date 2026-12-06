"""Automated tests for Phase 3.5 training-data readiness and QLoRA config."""

from pathlib import Path
import yaml

from data.check_training_readiness import _percentile


def test_percentile_helper() -> None:
    assert _percentile([10, 20, 30, 40], 50) == 25.0
    assert _percentile([], 50) == 0.0


def test_qlora_config_valid() -> None:
    cfg = yaml.safe_load(Path("configs/qlora.yaml").read_text(encoding="utf-8"))
    assert cfg["model"]["name"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg["model"]["load_in_4bit"] is True
    assert cfg["data"]["max_seq_length"] == 3072
    assert cfg["training"]["seed"] == 42
    assert cfg["training"]["gradient_checkpointing"] is True
