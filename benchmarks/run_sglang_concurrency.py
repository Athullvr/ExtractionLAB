"""Phase 3B Controlled SGLang Concurrency Benchmark (C=1, 2, 4)."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import threading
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


def _send_one(messages: list[dict[str, str]], in_tok: int, tokenizer: Any) -> dict[str, Any]:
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
        with urllib.request.urlopen(req, timeout=180) as r:
            resp = json.loads(r.read().decode())
        dur = time.perf_counter() - t0
        raw = resp["choices"][0]["message"]["content"]
        out_tok = int(
            resp.get("usage", {}).get(
                "completion_tokens", len(tokenizer.encode(raw, add_special_tokens=False))
            )
        )
        return {"ok": True, "latency": dur, "in_tok": in_tok, "out_tok": out_tok, "err": None}
    except urllib.error.HTTPError as e:
        return {"ok": False, "latency": time.perf_counter() - t0, "in_tok": in_tok, "out_tok": 0, "err": f"HTTP {e.code}"}
    except Exception as e:
        return {"ok": False, "latency": time.perf_counter() - t0, "in_tok": in_tok, "out_tok": 0, "err": str(e)}


def run_level(
    concurrency: int,
    prompts: list[tuple[list[dict[str, str]], int]],
    tokenizer: Any,
) -> dict[str, Any]:
    vram_samples: list[float] = []
    stop_poll = threading.Event()

    def _poll() -> None:
        while not stop_poll.is_set():
            v = _get_vram_mb()
            if v is not None:
                vram_samples.append(v)
            stop_poll.wait(0.5)

    poller = threading.Thread(target=_poll, daemon=True)
    poller.start()

    t_wall0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_send_one, msgs, in_tok, tokenizer) for msgs, in_tok in prompts]
        for f in as_completed(futs):
            results.append(f.result())
    wall_time = time.perf_counter() - t_wall0

    stop_poll.set()
    poller.join(timeout=2.0)

    ok_res = [r for r in results if r["ok"]]
    err_res = [r for r in results if not r["ok"]]
    lats = sorted(r["latency"] for r in ok_res)
    sum_in = sum(r["in_tok"] for r in ok_res)
    sum_out = sum(r["out_tok"] for r in ok_res)

    return {
        "concurrency": concurrency,
        "total_requests": len(prompts),
        "successful_requests": len(ok_res),
        "error_count": len(err_res),
        "sample_errors": [r["err"] for r in err_res[:5]],
        "wall_time_seconds": round(wall_time, 3),
        "requests_per_second": round(len(ok_res) / max(1e-6, wall_time), 4),
        "input_tokens_per_second": round(sum_in / max(1e-6, wall_time), 2),
        "output_tokens_per_second": round(sum_out / max(1e-6, wall_time), 2),
        "p50_latency_seconds": round(_percentile(lats, 50.0) or 0.0, 4),
        "p95_latency_seconds": round(_percentile(lats, 95.0) or 0.0, 4),
        "max_latency_seconds": round(lats[-1], 4) if lats else 0.0,
        "vram_poll_interval_sec": 0.5,
        "vram_max_sampled_mb": max(vram_samples) if vram_samples else None,
        "vram_samples_count": len(vram_samples),
    }


def main() -> None:
    baseline = json.loads(Path("reports/phase3_5_baseline_100.json").read_text(encoding="utf-8"))
    record_ids: list[str] = baseline["record_ids"]
    fp = hashlib.sha256("\n".join(record_ids).encode("utf-8")).hexdigest()[:16]
    assert fp == "7717feca87d04caf"

    ds_val = load_dataset("interfaze-ai/sob", split="validation")
    by_id = {r["record_id"]: r for r in ds_val}
    examples = [by_id[rid] for rid in record_ids]

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    prompts: list[tuple[list[dict[str, str]], int]] = []
    for ex in examples:
        msgs = build_messages(ex["context"], json.loads(ex["json_schema"]), ex["question"])
        p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        in_tok = len(tokenizer.encode(p_str, add_special_tokens=False))
        prompts.append((msgs, in_tok))

    levels_out: list[dict[str, Any]] = []
    for c in [1, 2, 4]:
        res = run_level(c, prompts, tokenizer)
        levels_out.append(res)
        print(f"Concurrency {c}:", json.dumps(res, indent=2))
        if res["error_count"] > 5:
            print(f"Safety gate triggered at concurrency {c}: {res['error_count']} errors.")
            break

    Path("reports/sglang_concurrency_benchmark.json").write_text(
        json.dumps({"eval_set_fingerprint": fp, "levels": levels_out}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
