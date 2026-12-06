"""Phase 4A QLoRA compatibility and GPU memory smoke test."""

import json
from pathlib import Path
import time
from typing import Any

import bitsandbytes as bnb
from datasets import load_dataset
import peft
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import yaml

from training.data_utils import filter_by_max_seq_length, format_training_example


def run_seq_len_smoke(
    model: Any,
    tokenizer: Any,
    raw_examples: list[dict[str, Any]],
    max_seq_length: int,
    grad_accum: int = 4,
) -> dict[str, Any]:
    formatted = []
    for row in raw_examples:
        item = format_training_example(
            document=row["context"],
            schema=json.loads(row["json_schema"]),
            instruction=row["question"],
            target_json=row["ground_truth"],
            tokenizer=tokenizer,
        )
        item["record_id"] = row["record_id"]
        formatted.append(item)

    kept, dropped = filter_by_max_seq_length(formatted, max_seq_length=max_seq_length)
    if not kept:
        return {"status": "skipped_all_exceed_max_seq_length", "dropped": dropped}

    torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-4
    )
    model.train()
    optimizer.zero_grad()

    t0 = time.perf_counter()
    losses = []
    try:
        for idx, ex in enumerate(kept[:grad_accum]):
            input_ids = torch.tensor([ex["input_ids"]], device=model.device)
            out = model(input_ids=input_ids, labels=input_ids)
            loss = out.loss / grad_accum
            loss.backward()
            losses.append(float(out.loss.detach().cpu()))
        optimizer.step()
        optimizer.zero_grad()
    except torch.OutOfMemoryError as e:
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        return {
            "status": "oom",
            "max_seq_length": max_seq_length,
            "error": str(e).splitlines()[0],
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2),
        }
    step_time = time.perf_counter() - t0

    return {
        "status": "passed",
        "max_seq_length": max_seq_length,
        "kept_count": len(kept),
        "dropped_count": len(dropped),
        "dropped_ids": dropped,
        "losses": [round(l, 4) for l in losses],
        "step_time_seconds": round(step_time, 3),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2),
    }


def main() -> None:
    cfg = yaml.safe_load(Path("configs/qlora_smoke.yaml").read_text(encoding="utf-8"))
    model_name = cfg["model"]["name"]

    versions = {
        "python": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}.{__import__('sys').version_info.micro}",
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "bitsandbytes": bnb.__version__,
    }

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        target_modules=cfg["lora"]["target_modules"],
        bias=cfg["lora"]["bias"],
        task_type=cfg["lora"]["task_type"],
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    # Load 8 real examples from cleaned train manifest
    train_ids = set()
    with open(cfg["data"]["train_manifest"], "r", encoding="utf-8") as f:
        for line in f:
            train_ids.add(json.loads(line)["record_id"])
            if len(train_ids) >= 8:
                break

    ds = load_dataset("interfaze-ai/sob", split="train")
    raw_examples = [r for r in ds if r["record_id"] in train_ids][:8]

    res_2048 = run_seq_len_smoke(model, tokenizer, raw_examples, max_seq_length=2048)
    res_1536 = None
    res_3072 = None
    if res_2048.get("status") == "passed":
        res_3072 = run_seq_len_smoke(model, tokenizer, raw_examples, max_seq_length=3072)
    else:
        res_1536 = run_seq_len_smoke(model, tokenizer, raw_examples, max_seq_length=1536)

    # Checkpoint save & reload test
    ckpt_dir = Path(cfg["training"]["output_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    reloaded = PeftModel.from_pretrained(model.get_base_model(), ckpt_dir)
    ckpt_ok = reloaded is not None

    report = {
        "versions": versions,
        "trainable_params": trainable,
        "total_params": total,
        "smoke_2048": res_2048,
        "smoke_1536": res_1536,
        "smoke_3072": res_3072,
        "checkpoint_save_reload_ok": ckpt_ok,
    }
    Path("reports/phase4a_smoke_test.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
