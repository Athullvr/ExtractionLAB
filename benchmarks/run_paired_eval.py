"""Paired evaluation of Base Qwen2.5-1.5B-Instruct vs checkpoint-400 adapter on RTX 4050."""

import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from datasets import load_dataset
from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from evaluation.metrics import ExampleEvaluation, compute_metrics
from evaluation.relation_metrics import evaluate_leaf_entities
from src.extractor import build_messages, parse_and_validate


def evaluate_model(
    model: Any,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    label: str,
    eval_fingerprint: str,
    out_path: Path,
) -> dict[str, Any]:
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    evals: list[ExampleEvaluation] = []
    leaf_f1s: list[float] = []
    leaf_precs: list[float] = []
    leaf_recs: list[float] = []
    null_accs: list[float] = []
    raw_predictions: list[dict[str, Any]] = []

    for ex in examples:
        schema = json.loads(ex["json_schema"])
        expected = json.loads(ex["ground_truth"])
        messages = build_messages(ex["context"], schema, ex["question"])
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        in_tok = int(inputs["input_ids"].shape[1])

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        dur = time.perf_counter() - t0
        gen_ids = outputs[0][in_tok:]
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
        parsed, is_json, is_schema, schema_err = parse_and_validate(raw, schema)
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
        leaf_precs.append(leaf["precision"])
        leaf_recs.append(leaf["recall"])
        null_accs.append(leaf["null_accuracy"])

        raw_predictions.append(
            {
                "record_id": ex["record_id"],
                "is_valid_json": is_json,
                "is_schema_valid": is_schema,
                "schema_error": schema_err,
                "duration_seconds": round(dur, 4),
                "input_tokens": in_tok,
                "output_tokens": int(gen_ids.shape[0]),
                "raw_response": raw,
                "predicted": pred,
            }
        )

    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else None
    )
    metrics = compute_metrics(evals, peak_vram_mb=peak_vram)
    metrics["avg_leaf_entity_precision"] = round(sum(leaf_precs) / len(leaf_precs), 4)
    metrics["avg_leaf_entity_recall"] = round(sum(leaf_recs) / len(leaf_recs), 4)
    metrics["avg_leaf_entity_f1"] = round(sum(leaf_f1s) / len(leaf_f1s), 4)
    metrics["avg_null_accuracy"] = round(sum(null_accs) / len(null_accs), 4)
    metrics["eval_set_fingerprint"] = eval_fingerprint
    metrics["model_label"] = label

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"metrics": metrics, "predictions": raw_predictions}, indent=2),
        encoding="utf-8",
    )
    return metrics


def main() -> None:
    baseline_data = json.loads(
        Path("reports/phase3_5_baseline_100.json").read_text(encoding="utf-8")
    )
    record_ids: list[str] = baseline_data["record_ids"]
    eval_fingerprint = hashlib.sha256("\n".join(record_ids).encode("utf-8")).hexdigest()[:16]

    ds_val = load_dataset("interfaze-ai/sob", split="validation")
    by_id = {r["record_id"]: r for r in ds_val}
    examples = [by_id[rid] for rid in record_ids]

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # 1. Base model (NF4)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb_cfg, device_map="auto"
    )
    base_metrics = evaluate_model(
        base_model,
        tokenizer,
        examples,
        label="base_nf4",
        eval_fingerprint=eval_fingerprint,
        out_path=Path("reports/paired_eval_base_nf4.json"),
    )
    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Fine-tuned adapter (checkpoint-400, NF4)
    ft_base = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb_cfg, device_map="auto"
    )
    ft_model = PeftModel.from_pretrained(ft_base, "artifacts/checkpoint-400")
    ft_metrics = evaluate_model(
        ft_model,
        tokenizer,
        examples,
        label="adapter_checkpoint_400_nf4",
        eval_fingerprint=eval_fingerprint,
        out_path=Path("reports/paired_eval_adapter_400.json"),
    )

    print("BASE_NF4:", json.dumps(base_metrics, indent=2))
    print("ADAPTER_400_NF4:", json.dumps(ft_metrics, indent=2))


if __name__ == "__main__":
    main()
