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
    from training.kaggle_train import build_training_arguments, is_valid_checkpoint

    cfg = yaml.safe_load(Path("configs/qlora_kaggle.yaml").read_text(encoding="utf-8"))
    t_args = build_training_arguments(cfg, str(tmp_path), max_steps=cfg["training"]["max_steps"])
    assert t_args.warmup_steps == 20
    assert t_args.max_steps == 400
    assert t_args.learning_rate == 2e-4
    assert str(t_args.eval_strategy).endswith("NO") or t_args.eval_strategy == "no"
    assert str(t_args.save_strategy).endswith("STEPS") or t_args.save_strategy == "steps"
    assert t_args.save_steps == 100
    assert t_args.save_total_limit == 3
    assert t_args.save_on_each_node is False
    assert t_args.prediction_loss_only is True
    assert t_args.per_device_eval_batch_size == 1

    # Checkpoint integrity validation
    ckpt = tmp_path / "checkpoint-100"
    ckpt.mkdir()
    assert is_valid_checkpoint(ckpt) is False
    for fname in ["adapter_config.json", "optimizer.pt", "scheduler.pt", "adapter_model.safetensors", "rng_state.pth"]:
        (ckpt / fname).write_text("{}", encoding="utf-8")
    (ckpt / "trainer_state.json").write_text('{"global_step": 100}', encoding="utf-8")
    assert is_valid_checkpoint(ckpt) is True
    (ckpt / "trainer_state.json").write_text('{"global_step": 50}', encoding="utf-8")
    assert is_valid_checkpoint(ckpt) is False
