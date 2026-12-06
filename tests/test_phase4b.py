"""Automated tests for Phase 4B Colab supporting scripts and configs."""

import json
from pathlib import Path
import yaml

from training.colab_train import find_latest_checkpoint, load_baseline_record_ids


def test_qlora_colab_config() -> None:
    cfg = yaml.safe_load(Path("configs/qlora_colab.yaml").read_text(encoding="utf-8"))
    assert cfg["model"]["name"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg["data"]["candidate_seq_lengths"] == [2048, 3072]
    assert cfg["training"]["seed"] == 42
    assert 300 <= cfg["training"]["max_steps"] <= 500


def test_load_baseline_record_ids() -> None:
    ids = load_baseline_record_ids("reports/phase3_5_baseline_100.json")
    assert len(ids) == 100


def test_find_latest_checkpoint(tmp_path: Path) -> None:
    assert find_latest_checkpoint(tmp_path) is None
    (tmp_path / "checkpoint-100").mkdir()
    (tmp_path / "checkpoint-200").mkdir()
    assert find_latest_checkpoint(tmp_path).endswith("checkpoint-200")


def test_colab_notebook_valid_json() -> None:
    nb = json.loads(
        Path("notebooks/ExtractionLab_QLoRA_Colab.ipynb").read_text(encoding="utf-8")
    )
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
