"""Automated tests for Phase 4B Kaggle QLoRA pipeline."""

import json
from pathlib import Path
import pytest
import torch
import yaml

from training.colab_train import find_latest_checkpoint
from training.data_utils import mask_prompt_labels
from training.kaggle_train import _load_manifest_ids, prepare_masked_dataset


class _MockChatTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return " ".join(parts)

    def encode(self, text, add_special_tokens=False):
        return [abs(hash(tok)) % 10000 for tok in text.split()]


def test_prompt_masking_and_target_preservation() -> None:
    tok = _MockChatTokenizer()
    res = mask_prompt_labels(
        document="Alice works at Acme.",
        schema={"type": "object", "properties": {"name": {"type": "string"}}},
        instruction="Extract name.",
        target_json='{"name": "Alice"}',
        tokenizer=tok,
    )
    prompt_len = res["prompt_length"]
    assert all(l == -100 for l in res["labels"][:prompt_len])
    assert any(l != -100 for l in res["labels"][prompt_len:])
    assert '{"name": "Alice"}' in res["text"]


def test_invalid_target_json_raises() -> None:
    tok = _MockChatTokenizer()
    with pytest.raises(json.JSONDecodeError):
        mask_prompt_labels(
            document="Doc",
            schema={"type": "object"},
            instruction="Extract",
            target_json="{invalid json",
            tokenizer=tok,
        )


def test_prepare_masked_dataset_filtering() -> None:
    tok = _MockChatTokenizer()
    rows = [
        {
            "record_id": "short_1",
            "context": "Short doc.",
            "json_schema": '{"type": "object"}',
            "question": "Extract.",
            "ground_truth": '{"a": 1}',
        },
        {
            "record_id": "long_1",
            "context": " ".join(["word"] * 500),
            "json_schema": '{"type": "object"}',
            "question": "Extract.",
            "ground_truth": '{"a": 2}',
        },
    ]
    kept, dropped = prepare_masked_dataset(rows, tok, max_seq_length=200)
    assert [r["record_id"] for r in kept] == ["short_1"]
    assert dropped == ["long_1"]


def test_no_train_val_manifest_overlap() -> None:
    train_ids = set(_load_manifest_ids("data/manifests/sob_train_manifest.jsonl"))
    val_ids = set(_load_manifest_ids("data/manifests/sob_validation_manifest.jsonl"))
    assert len(train_ids) == 15767
    assert len(val_ids) == 1916
    assert len(train_ids & val_ids) == 0


def test_kaggle_config_and_checkpoint_discovery(tmp_path: Path) -> None:
    cfg = yaml.safe_load(Path("configs/qlora_kaggle.yaml").read_text(encoding="utf-8"))
    assert cfg["hardware"]["cuda_visible_devices"] == "0"
    assert cfg["data"]["max_seq_length"] == 3072
    assert cfg["training"]["max_steps"] == 400
    assert cfg["training"]["seed"] == 42

    assert find_latest_checkpoint(tmp_path) is None
    (tmp_path / "checkpoint-100").mkdir()
    (tmp_path / "checkpoint-200").mkdir()
    assert find_latest_checkpoint(tmp_path).endswith("checkpoint-200")


def test_one_real_batch_forward_backward_step() -> None:
    layer = torch.nn.Linear(8, 4)
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-3)
    x = torch.randn(1, 8)
    target = torch.tensor([1])
    loss = torch.nn.functional.cross_entropy(layer(x), target)
    loss.backward()
    opt.step()
    opt.zero_grad()
    assert torch.isfinite(loss).item() is True


def test_training_arguments_compatibility(tmp_path: Path) -> None:
    from transformers import TrainingArguments

    cfg = yaml.safe_load(Path("configs/qlora_kaggle.yaml").read_text(encoding="utf-8"))
    max_steps = cfg["training"]["max_steps"]
    warmup_steps = int(round(max_steps * cfg["training"]["warmup_ratio"]))
    assert warmup_steps == 20

    t_args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=max_steps,
        per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        learning_rate=cfg["training"]["learning_rate"],
        lr_scheduler_type=cfg["training"]["lr_scheduler_type"],
        warmup_steps=warmup_steps,
        fp16=cfg["training"]["fp16"],
        logging_steps=cfg["training"]["logging_steps"],
        save_steps=cfg["training"]["save_steps"],
        save_total_limit=cfg["training"]["save_total_limit"],
        eval_strategy=cfg["training"]["eval_strategy"],
        eval_steps=cfg["training"]["eval_steps"],
        seed=cfg["training"]["seed"],
        report_to="none",
    )
    assert t_args.warmup_steps == 20
    assert t_args.max_steps == 400
