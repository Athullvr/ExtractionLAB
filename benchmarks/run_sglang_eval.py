"""Paired 100-record evaluation of extractionlab adapter through SGLang (FP16)."""

import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any
import urllib.request

from datasets import load_dataset
from transformers import AutoTokenizer

from evaluation.metrics import ExampleEvaluation, compute_metrics
from evaluation.relation_metrics import evaluate_leaf_entities
from src.extractor import build_messages, parse_and_validate


def _get_vram_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return None


def main() -> None:
    baseline = json.loads(Path("reports/phase3_5_baseline_100.json").read_text(encoding="utf-8"))
    record_ids: list[str] = baseline["record_ids"]
    fp = hashlib.sha256("\n".join(record_ids).encode("utf-8")).hexdigest()[:16]
    assert fp == "7717feca87d04caf", f"Unexpected fingerprint: {fp}"

    ds_val = load_dataset("interfaze-ai/sob", split="validation")
    by_id = {r["record_id"]: r for r in ds_val}
    examples = [by_id[rid] for rid in record_ids]

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

    # 1. Preflight: verify all 100 records fit within context_length=4608 (input + 512 <= 4608)
    oversized: list[dict[str, Any]] = []
    prompts_and_tokens: list[tuple[list[dict[str, str]], int]] = []
    for ex in examples:
        schema = json.loads(ex["json_schema"])
        msgs = build_messages(ex["context"], schema, ex["question"])
        prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        in_tok = len(tokenizer.encode(prompt_str, add_special_tokens=False))
        if in_tok + 512 > 4608:
            oversized.append({"record_id": ex["record_id"], "input_tokens": in_tok, "total": in_tok + 512})
        prompts_and_tokens.append((msgs, in_tok))

    if oversized:
        print(json.dumps({"preflight": "FAILED", "oversized_count": len(oversized), "oversized": oversized}, indent=2))
        raise SystemExit(1)

    vram_before = _get_vram_mb()
    evals: list[ExampleEvaluation] = []
    leaf_precs, leaf_recs, leaf_f1s, null_accs = [], [], [], []
    raw_predictions: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    total_dur = 0.0

    for idx, (ex, (msgs, in_tok)) in enumerate(zip(examples, prompts_and_tokens)):
        schema = json.loads(ex["json_schema"])
        expected = json.loads(ex["ground_truth"])
        payload = json.dumps({
            "model": "extractionlab",
            "messages": msgs,
            "temperature": 0.0,
            "max_tokens": 512,
        }).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:30000/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read().decode())
        dur = time.perf_counter() - t0
        total_dur += dur

        raw = resp["choices"][0]["message"]["content"]
        out_tok = int(resp.get("usage", {}).get("completion_tokens", len(tokenizer.encode(raw, add_special_tokens=False))))
        parsed, is_json, is_schema, schema_err = parse_and_validate(raw, schema)
        pred = parsed if isinstance(parsed, dict) else None

        evals.append(
            ExampleEvaluation(
                example_id=ex["record_id"],
                is_valid_json=is_json,
                is_schema_valid=is_schema,
                duration_seconds=dur,
                input_tokens=in_tok,
                output_tokens=out_tok,
                expected=expected,
                predicted=pred,
            )
        )
        leaf = evaluate_leaf_entities(expected, pred)
        leaf_precs.append(leaf["precision"])
        leaf_recs.append(leaf["recall"])
        leaf_f1s.append(leaf["f1"])
        null_accs.append(leaf["null_accuracy"])

        if not is_schema:
            errors.append({"record_id": ex["record_id"], "is_valid_json": is_json, "schema_error": schema_err})

        raw_predictions.append({
            "record_id": ex["record_id"],
            "is_valid_json": is_json,
            "is_schema_valid": is_schema,
            "schema_error": schema_err,
            "duration_seconds": round(dur, 4),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "raw_response": raw,
            "predicted": pred,
        })

    vram_after = _get_vram_mb()
    metrics = compute_metrics(evals, peak_vram_mb=vram_after)
    metrics["avg_leaf_entity_precision"] = round(sum(leaf_precs) / len(leaf_precs), 4)
    metrics["avg_leaf_entity_recall"] = round(sum(leaf_recs) / len(leaf_recs), 4)
    metrics["avg_leaf_entity_f1"] = round(sum(leaf_f1s) / len(leaf_f1s), 4)
    metrics["avg_null_accuracy"] = round(sum(null_accs) / len(null_accs), 4)
    metrics["throughput_req_per_sec"] = round(len(examples) / max(1e-6, total_dur), 4)
    metrics["vram_before_mb"] = vram_before
    metrics["vram_after_mb"] = vram_after
    metrics["eval_set_fingerprint"] = fp
    metrics["model_label"] = "sglang_extractionlab_fp16"
    metrics["precision_note"] = "SGLang server uses FP16; Transformers paired evaluation used 4-bit NF4."

    out_path = Path("reports/paired_eval_sglang_adapter_400.json")
    out_path.write_text(
        json.dumps({"metrics": metrics, "errors": errors, "predictions": raw_predictions}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_field_accuracy"}, indent=2))


if __name__ == "__main__":
    main()
