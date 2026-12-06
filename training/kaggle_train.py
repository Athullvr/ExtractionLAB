"""End-to-end Phase 4B Kaggle QLoRA pilot training script (GPU 0 only)."""

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import yaml


def _load_manifest_ids(path: str | Path) -> list[str]:
    ids: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            ids.append(json.loads(line)["record_id"])
    return ids


def prepare_masked_dataset(
    raw_rows: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_length: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Format rows with assistant-only label masking and filter by max_seq_length."""
    from training.data_utils import filter_by_max_seq_length, mask_prompt_labels

    formatted: list[dict[str, Any]] = []
    for r in raw_rows:
        item = mask_prompt_labels(
            document=r["context"],
            schema=json.loads(r["json_schema"]),
            instruction=r["question"],
            target_json=r["ground_truth"],
            tokenizer=tokenizer,
        )
        item["record_id"] = r["record_id"]
        formatted.append(item)
    return filter_by_max_seq_length(formatted, max_seq_length=max_seq_length)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/qlora_kaggle.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["hardware"]["cuda_visible_devices"])

    from datasets import Dataset, load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    from training.colab_train import detect_gpu_info, find_latest_checkpoint

    train_ids = set(_load_manifest_ids(cfg["data"]["train_manifest"]))
    val_ids = set(_load_manifest_ids(cfg["data"]["validation_manifest"]))
    assert len(train_ids & val_ids) == 0, "Train/validation manifest overlap detected!"

    model_name = cfg["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds_train = load_dataset(cfg["data"]["source_dataset"], split="train")
    ds_val = load_dataset(cfg["data"]["source_dataset"], split="validation")

    raw_train = [r for r in ds_train if r["record_id"] in train_ids]
    raw_val = [r for r in ds_val if r["record_id"] in val_ids]

    max_len = cfg["data"]["max_seq_length"]
    train_kept, train_dropped = prepare_masked_dataset(raw_train, tokenizer, max_len)
    val_kept, val_dropped = prepare_masked_dataset(raw_val, tokenizer, max_len)

    train_ds = Dataset.from_list(
        [{"input_ids": x["input_ids"], "labels": x["labels"]} for x in train_kept]
    )
    val_ds = Dataset.from_list(
        [{"input_ids": x["input_ids"], "labels": x["labels"]} for x in val_kept]
    )

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=cfg["model"]["load_in_4bit"],
        bnb_4bit_quant_type=cfg["model"]["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=cfg["model"]["bnb_4bit_use_double_quant"],
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb_cfg, device_map="auto"
    )
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=cfg["training"]["gradient_checkpointing"]
    )
    lora_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        target_modules=cfg["lora"]["target_modules"],
        bias=cfg["lora"]["bias"],
        task_type=cfg["lora"]["task_type"],
    )
    model = get_peft_model(model, lora_cfg)

    out_dir = Path(cfg["training"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    max_steps = args.max_steps or cfg["training"]["max_steps"]
    warmup_steps = int(round(max_steps * cfg["training"]["warmup_ratio"]))

    t_args = TrainingArguments(
        output_dir=str(out_dir),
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

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)
    trainer = Trainer(
        model=model,
        args=t_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    resume_ckpt = find_latest_checkpoint(out_dir)
    train_out = trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed = time.perf_counter() - t0

    adapter_dir = out_dir / "final_adapter"
    model.save_pretrained(adapter_dir)

    summary = {
        "gpu": detect_gpu_info(),
        "config": cfg,
        "dataset_stats": {
            "train_kept": len(train_kept),
            "train_dropped": len(train_dropped),
            "train_dropped_ids": train_dropped[:50],
            "val_kept": len(val_kept),
            "val_dropped": len(val_dropped),
        },
        "train_loss": float(train_out.training_loss),
        "elapsed_seconds": round(elapsed, 2),
        "peak_vram_mb": (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            if torch.cuda.is_available()
            else None
        ),
    }
    (out_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
