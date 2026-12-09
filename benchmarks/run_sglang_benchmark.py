"""Phase 3A SGLang single-request serving baseline benchmark (5 warmup + 100 measured)."""

import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any
import urllib.error
import urllib.request

from datasets import load_dataset
from transformers import AutoTokenizer

from evaluation.metrics import _percentile
from src.extractor import build_messages


def _get_vram_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return None


def _send_request(messages: list[dict[str, str]], tokenizer: Any) -> tuple[float, int, str | None]:
    payload = json.dumps({
        "model": "extractionlab",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 512,
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:30000/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read().decode())
        dur = time.perf_counter() - t0
        raw = resp["choices"][0]["message"]["content"]
        out_tok = int(
            resp.get("usage", {}).get(
                "completion_tokens", len(tokenizer.encode(raw, add_special_tokens=False))
            )
        )
        return dur, out_tok, None
    except urllib.error.HTTPError as e:
        return time.perf_counter() - t0, 0, f"HTTP {e.code}"
    except Exception as e:
        return time.perf_counter() - t0, 0, str(e)


def main() -> None:
    baseline = json.loads(Path("reports/phase3_5_baseline_100.json").read_text(encoding="utf-8"))
    record_ids: list[str] = baseline["record_ids"]
    fp = hashlib.sha256("\n".join(record_ids).encode("utf-8")).hexdigest()[:16]
    assert fp == "7717feca87d04caf"

    ds_val = load_dataset("interfaze-ai/sob", split="validation")
    by_id = {r["record_id"]: r for r in ds_val}
    examples = [by_id[rid] for rid in record_ids]

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    prompts: list[tuple[str, list[dict[str, str]], int]] = []
    for ex in examples:
        msgs = build_messages(ex["context"], json.loads(ex["json_schema"]), ex["question"])
        p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        in_tok = len(tokenizer.encode(p_str, add_special_tokens=False))
        if in_tok + 512 > 4608:
            raise RuntimeError(f"Record {ex['record_id']} exceeds context_length=4608 ({in_tok + 512})")
        prompts.append((ex["record_id"], msgs, in_tok))

    vram_before = _get_vram_mb()

    # A. Warm-up (5 requests, excluded from aggregate metrics)
    for _, msgs, _ in prompts[:5]:
        _send_request(msgs, tokenizer)

    # B. Measured run (100 requests sequentially)
    latencies: list[float] = []
    in_tokens: list[int] = []
    out_tokens: list[int] = []
    errors: list[dict[str, Any]] = []
    peak_vram = vram_before or 0.0
    total_wall_start = time.perf_counter()

    for rid, msgs, in_tok in prompts:
        dur, out_tok, err = _send_request(msgs, tokenizer)
        cur_vram = _get_vram_mb()
        if cur_vram is not None and cur_vram > peak_vram:
            peak_vram = cur_vram
        if err is not None:
            errors.append({"record_id": rid, "error": err})
        else:
            latencies.append(dur)
            in_tokens.append(in_tok)
            out_tokens.append(out_tok)

    total_wall = time.perf_counter() - total_wall_start
    vram_after = _get_vram_mb()
    sorted_lat = sorted(latencies)
    sum_in = sum(in_tokens)
    sum_out = sum(out_tokens)

    summary = {
        "eval_set_fingerprint": fp,
        "warmup_requests": 5,
        "measured_requests": len(prompts),
        "successful_requests": len(latencies),
        "error_count": len(errors),
        "mean_latency_seconds": round(sum(latencies) / max(1, len(latencies)), 4),
        "p50_latency_seconds": round(_percentile(sorted_lat, 50.0) or 0.0, 4),
        "p95_latency_seconds": round(_percentile(sorted_lat, 95.0) or 0.0, 4),
        "requests_per_second": round(len(latencies) / max(1e-6, total_wall), 4),
        "input_tokens_per_second": round(sum_in / max(1e-6, total_wall), 2),
        "output_tokens_per_second": round(sum_out / max(1e-6, total_wall), 2),
        "mean_input_tokens": round(sum_in / max(1, len(in_tokens)), 2),
        "mean_output_tokens": round(sum_out / max(1, len(out_tokens)), 2),
        "vram_before_mb": vram_before,
        "vram_peak_nvidia_smi_mb": peak_vram,
        "vram_after_mb": vram_after,
        "methodology": "End-to-end client-side HTTP latency (includes JSON serialization and HTTP round-trip).",
    }

    Path("reports/sglang_baseline_benchmark.json").write_text(
        json.dumps({"summary": summary, "errors": errors}, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
