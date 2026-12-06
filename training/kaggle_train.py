"""End-to-end Phase 4B Kaggle QLoRA pilot training, preflight, and evaluation (GPU 0 only)."""

import argparse
import inspect
import json
import os
from pathlib import Path
import tempfile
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


def build_training_arguments(
    cfg: dict[str, Any],
    output_dir: str,
    max_steps: int,
    eval_strategy_override: str | None = None,
) -> Any:
    """Introspect TrainingArguments.__init__ and build compatible arguments."""
    from transformers import TrainingArguments

    sig = inspect.signature(TrainingArguments.__init__).parameters
    t_cfg = cfg["training"]
    warmup_ratio = float(t_cfg.get("warmup_ratio", 0.05))
    warmup_steps = int(round(max_steps * warmup_ratio))

    kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "max_steps": max_steps,
        "per_device_train_batch_size": t_cfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": t_cfg["gradient_accumulation_steps"],
        "learning_rate": t_cfg["learning_rate"],
        "lr_scheduler_type": t_cfg["lr_scheduler_type"],
        "fp16": t_cfg["fp16"],
        "logging_steps": t_cfg["logging_steps"],
        "save_strategy": t_cfg.get("save_strategy", "steps"),
        "save_steps": t_cfg["save_steps"],
        "save_total_limit": t_cfg["save_total_limit"],
        "seed": t_cfg["seed"],
        "report_to": "none",
    }

    if "save_on_each_node" in sig:
        kwargs["save_on_each_node"] = False
    if "prediction_loss_only" in sig:
        kwargs["prediction_loss_only"] = True
    if "per_device_eval_batch_size" in sig:
        kwargs["per_device_eval_batch_size"] = 1

    if "warmup_steps" in sig:
        kwargs["warmup_steps"] = warmup_steps
    elif "warmup_ratio" in sig:
        kwargs["warmup_ratio"] = warmup_ratio
    else:
        raise RuntimeError("TrainingArguments supports neither warmup_steps nor warmup_ratio")

    eval_strat = eval_strategy_override or t_cfg.get("eval_strategy", "no")
    if "eval_strategy" in sig:
        kwargs["eval_strategy"] = eval_strat
    elif "evaluation_strategy" in sig:
        kwargs["evaluation_strategy"] = eval_strat
    if eval_strat != "no" and "eval_steps" in sig:
        kwargs["eval_steps"] = t_cfg.get("eval_steps", 100)

    unsupported = [k for k in kwargs if k not in sig]
    if unsupported:
        raise RuntimeError(f"Unsupported TrainingArguments parameters: {unsupported}")

    return TrainingArguments(**kwargs)


def run_preflight(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run genuine 11-point Kaggle preflight without starting the 400-step run."""
    import bitsandbytes as bnb
    from datasets import Dataset, load_dataset
    import peft
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    import torch
    import transformers
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
    )
    from training.colab_train import detect_gpu_info

    versions = {
        "python": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}.{__import__('sys').version_info.micro}",
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "bitsandbytes": bnb.__version__,
    }
    gpu = detect_gpu_info()
    if not gpu.get("cuda_available"):
        raise RuntimeError("CUDA is not available in preflight!")

    model_name = cfg["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb_cfg, device_map="auto"
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg["lora"]["r"],
            lora_alpha=cfg["lora"]["lora_alpha"],
            lora_dropout=cfg["lora"]["lora_dropout"],
            target_modules=cfg["lora"]["target_modules"],
            bias=cfg["lora"]["bias"],
            task_type=cfg["lora"]["task_type"],
        ),
    )

    train_ids = set(_load_manifest_ids(cfg["data"]["train_manifest"]))
    ds_train = load_dataset(cfg["data"]["source_dataset"], split="train")
    one_row = next(r for r in ds_train if r["record_id"] in train_ids)
    kept, _ = prepare_masked_dataset([one_row], tokenizer, cfg["data"]["max_seq_length"])
    if not kept:
        raise RuntimeError("Selected preflight example exceeded max_seq_length!")

    ex = kept[0]
    input_ids = torch.tensor([ex["input_ids"]], device=model.device)
    labels = torch.tensor([ex["labels"]], device=model.device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    model.train()
    out = model(input_ids=input_ids, labels=labels)
    out.loss.backward()
    opt.step()
    opt.zero_grad()

    with tempfile.TemporaryDirectory() as tmpdir:
        t_args = build_training_arguments(cfg, tmpdir, max_steps=1, eval_strategy_override="no")
        ds_dummy = Dataset.from_list([{"input_ids": ex["input_ids"], "labels": ex["labels"]}])
        collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)
        trainer_sig = inspect.signature(Trainer.__init__).parameters
        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "args": t_args,
            "train_dataset": ds_dummy,
            "data_collator": collator,
        }
        if "processing_class" in trainer_sig:
            trainer_kwargs["processing_class"] = tokenizer
        elif "tokenizer" in trainer_sig:
            trainer_kwargs["tokenizer"] = tokenizer
        _ = Trainer(**trainer_kwargs)

        ckpt_dir = Path(tmpdir) / "preflight_ckpt"
        model.save_pretrained(ckpt_dir)
        _ = PeftModel.from_pretrained(model.get_base_model(), ckpt_dir)

    report = {
        "preflight_status": "PASSED",
        "versions": versions,
        "gpu": gpu,
        "loss": round(float(out.loss.detach().cpu()), 4),
    }
    print(json.dumps(report, indent=2))
    return report


def evaluate_baseline_100(model: Any, tokenizer: Any, cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Evaluate trained adapter on the exact 100 validation record_ids."""
    from datasets import load_dataset
    import torch
    from evaluation.metrics import ExampleEvaluation, compute_metrics
    from evaluation.relation_metrics import evaluate_leaf_entities
    from src.extractor import build_messages, parse_and_validate
    from training.colab_train import load_baseline_record_ids

    target_ids = load_baseline_record_ids(cfg["data"]["baseline_100_path"])
    target_set = set(target_ids)
    ds_val = load_dataset(cfg["data"]["source_dataset"], split="validation")
    examples = [r for r in ds_val if r["record_id"] in target_set]

    model.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    evals: list[ExampleEvaluation] = []
    leaf_f1s: list[float] = []
    null_accs: list[float] = []

    for ex in examples:
        schema = json.loads(ex["json_schema"])
        expected = json.loads(ex["ground_truth"])
        messages = build_messages(ex["context"], schema, ex["question"])
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        in_tok = int(inputs["input_ids"].shape[1])

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        dur = time.perf_counter() - t0
        gen_ids = outputs[0][in_tok:]
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
        parsed, is_json, is_schema, _ = parse_and_validate(raw, schema)
        pred = parsed if isinstance(parsed, dict) else None

        evals.append(
            ExampleEvaluation(
                example_id=ex["record_id"],
                is_valid_json=is_json,
                is_schema_valid=is_schema,
                duration_seconds=dur,
                input_tokens=in_tok,
                output_tokens=int(gen_ids.shape[0]),
                expected=expected,
                predicted=pred,
            )
        )
        leaf = evaluate_leaf_entities(expected, pred)
        leaf_f1s.append(leaf["f1"])
        null_accs.append(leaf["null_accuracy"])

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else None
    metrics = compute_metrics(evals, peak_vram_mb=peak_vram)
    metrics["avg_leaf_entity_f1"] = round(sum(leaf_f1s) / max(1, len(leaf_f1s)), 4)
    metrics["avg_null_accuracy"] = round(sum(null_accs) / max(1, len(null_accs)), 4)
    (out_dir / "validation_comparison.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def is_valid_checkpoint(ckpt_dir: str | Path) -> bool:
    """Verify a checkpoint directory contains required state files and matching global_step."""
    p = Path(ckpt_dir)
    if not p.is_dir():
        return False
    required = ["adapter_config.json", "trainer_state.json", "optimizer.pt", "scheduler.pt"]
    has_weights = (p / "adapter_model.safetensors").exists() or (p / "adapter_model.bin").exists()
    has_rng = (p / "rng_state.pth").exists() or any(p.glob("rng_state_*.pth"))
    if not (has_weights and has_rng and all((p / f).exists() for f in required)):
        return False
    try:
        state = json.loads((p / "trainer_state.json").read_text(encoding="utf-8"))
        if p.name.startswith("checkpoint-"):
            expected_step = int(p.name.split("-")[-1])
            if int(state.get("global_step", -1)) != expected_step:
                return False
    except Exception:
        return False
    return True


def run_smoke_test(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run 2-step Kaggle GPU checkpoint save & resume smoke test in a temp directory."""
    import gc
    from datasets import Dataset, load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
    )
    from training.colab_train import detect_gpu_info

    model_name = cfg["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ids = set(_load_manifest_ids(cfg["data"]["train_manifest"]))
    ds_train = load_dataset(cfg["data"]["source_dataset"], split="train")
    raw_rows = [r for r in ds_train if r["record_id"] in train_ids][:16]
    kept, _ = prepare_masked_dataset(raw_rows, tokenizer, cfg["data"]["max_seq_length"])
    if len(kept) < 2:
        raise RuntimeError("Need at least 2 examples for 2-step smoke test.")
    ds_smoke = Dataset.from_list([{"input_ids": x["input_ids"], "labels": x["labels"]} for x in kept[:16]])
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)

    def _make_model():
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        m = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_cfg, device_map="auto")
        m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True)
        return get_peft_model(
            m,
            LoraConfig(
                r=cfg["lora"]["r"],
                lora_alpha=cfg["lora"]["lora_alpha"],
                lora_dropout=cfg["lora"]["lora_dropout"],
                target_modules=cfg["lora"]["target_modules"],
                bias=cfg["lora"]["bias"],
                task_type=cfg["lora"]["task_type"],
            ),
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        # Phase 1: run 1 step and save checkpoint-1
        m1 = _make_model()
        t_args_1 = build_training_arguments(cfg, tmpdir, max_steps=1, eval_strategy_override="no")
        t_args_1.save_steps = 1
        trainer_1 = Trainer(model=m1, args=t_args_1, train_dataset=ds_smoke, data_collator=collator)
        trainer_1.train()
        ckpt_1 = Path(tmpdir) / "checkpoint-1"
        if not is_valid_checkpoint(ckpt_1):
            raise RuntimeError(f"Smoke test checkpoint-1 invalid at {ckpt_1}")

        del trainer_1, m1
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Phase 2: reload into fresh Trainer/model and resume to step 2
        m2 = _make_model()
        t_args_2 = build_training_arguments(cfg, tmpdir, max_steps=2, eval_strategy_override="no")
        t_args_2.save_steps = 1
        trainer_2 = Trainer(model=m2, args=t_args_2, train_dataset=ds_smoke, data_collator=collator)
        trainer_2.train(resume_from_checkpoint=str(ckpt_1))
        if trainer_2.state.global_step != 2:
            raise RuntimeError(f"Expected global_step=2 after resume, got {trainer_2.state.global_step}")

        peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else None
        report = {
            "smoke_test_status": "PASSED",
            "gpu": detect_gpu_info(),
            "checkpoint_1_valid": True,
            "resumed_global_step": trainer_2.state.global_step,
            "peak_vram_mb": peak_vram,
        }
        print(json.dumps(report, indent=2))
        return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/qlora_kaggle.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume-from-checkpoint", type=str, default="auto")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["hardware"]["cuda_visible_devices"])

    if args.preflight:
        run_preflight(cfg)
        return
    if args.smoke_test:
        run_smoke_test(cfg)
        return

    out_dir = Path(cfg["training"]["output_dir"])
    adapter_dir = out_dir / "final_adapter"
    if adapter_dir.exists():
        raise RuntimeError(f"Completed run already exists at {adapter_dir}. Refusing to overwrite.")

    from datasets import Dataset, load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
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

    train_ds = Dataset.from_list([{"input_ids": x["input_ids"], "labels": x["labels"]} for x in train_kept])
    val_ds = Dataset.from_list([{"input_ids": x["input_ids"], "labels": x["labels"]} for x in val_kept])

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_cfg, device_map="auto")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg["training"]["gradient_checkpointing"])
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg["lora"]["r"],
            lora_alpha=cfg["lora"]["lora_alpha"],
            lora_dropout=cfg["lora"]["lora_dropout"],
            target_modules=cfg["lora"]["target_modules"],
            bias=cfg["lora"]["bias"],
            task_type=cfg["lora"]["task_type"],
        ),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Resolved output_dir: {out_dir.resolve()}")
    max_steps = args.max_steps or cfg["training"]["max_steps"]
    t_args = build_training_arguments(cfg, str(out_dir), max_steps=max_steps)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)

    trainer_sig = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": t_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": collator,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    resume_ckpt: str | None = None
    if args.resume_from_checkpoint == "auto":
        cand = find_latest_checkpoint(out_dir)
        if cand and is_valid_checkpoint(cand):
            resume_ckpt = cand
    elif args.resume_from_checkpoint and args.resume_from_checkpoint.lower() != "none":
        if not is_valid_checkpoint(args.resume_from_checkpoint):
            raise RuntimeError(f"Invalid checkpoint for resume: {args.resume_from_checkpoint}")
        resume_ckpt = args.resume_from_checkpoint

    train_out = trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed = time.perf_counter() - t0

    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    val_metrics = evaluate_baseline_100(model, tokenizer, cfg, out_dir)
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
        "log_history": trainer.state.log_history,
        "validation_100_metrics": val_metrics,
        "elapsed_seconds": round(elapsed, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else None,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
