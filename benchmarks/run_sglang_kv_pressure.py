"""Phase 3F SGLang KV-Cache Capacity and Pressure Benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import threading
import time
from typing import Any
import urllib.request

from datasets import load_dataset
from transformers import AutoTokenizer

from benchmarks.run_sglang_concurrency import _get_vram_mb, _send_one
from benchmarks.run_sglang_heterogeneous import build_heterogeneous_workloads
from evaluation.metrics import _percentile
from src.extractor import build_messages


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Extract scalar sglang:* gauge/counter values from Prometheus text."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#") or not line.startswith("sglang:"):
            continue
        m = re.match(r"^(sglang:[a-zA-Z0-9_]+)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)", line)
        if m:
            name, val = m.group(1), float(m.group(2))
            out[name] = val
    return out


def _scrape_metrics() -> dict[str, float]:
    try:
        with urllib.request.urlopen("http://127.0.0.1:30000/metrics", timeout=5) as r:
            return parse_prometheus_metrics(r.read().decode("utf-8"))
    except Exception:
        return {}


def run_kv_pressure_workload(
    concurrency: int,
    workload_name: str,
    prompts: list[tuple[list[dict[str, str]], int]],
    tokenizer: Any,
) -> dict[str, Any]:
    vram_samples: list[float] = []
    prom_samples: list[dict[str, float]] = []
    stop_poll = threading.Event()

    def _poll() -> None:
        while not stop_poll.is_set():
            v = _get_vram_mb()
            if v is not None:
                vram_samples.append(v)
            pm = _scrape_metrics()
            if pm:
                prom_samples.append(pm)
            stop_poll.wait(0.5)

    poller = threading.Thread(target=_poll, daemon=True)
    poller.start()

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_send_one, msgs, in_tok, tokenizer) for msgs, in_tok in prompts]
        for f in as_completed(futs):
            results.append(f.result())
    wall_time = time.perf_counter() - t0

    stop_poll.set()
    poller.join(timeout=2.0)

    ok_res = [r for r in results if r["ok"]]
    err_res = [r for r in results if not r["ok"]]
    lats = sorted(r["latency"] for r in ok_res)
    sum_in = sum(r["in_tok"] for r in ok_res)
    sum_out = sum(r["out_tok"] for r in ok_res)

    peak_token_usage = max((s.get("sglang:token_usage", 0.0) for s in prom_samples), default=0.0)
    max_running = max((s.get("sglang:num_running_reqs", 0.0) for s in prom_samples), default=0.0)
    max_waiting = max((s.get("sglang:num_waiting_reqs", 0.0) for s in prom_samples), default=0.0)

    return {
        "concurrency": concurrency,
        "workload": workload_name,
        "successful_requests": len(ok_res),
        "error_count": len(err_res),
        "wall_time_seconds": round(wall_time, 3),
        "requests_per_second": round(len(ok_res) / max(1e-6, wall_time), 4),
        "input_tokens_per_second": round(sum_in / max(1e-6, wall_time), 2),
        "output_tokens_per_second": round(sum_out / max(1e-6, wall_time), 2),
        "p50_latency_seconds": round(_percentile(lats, 50.0) or 0.0, 4),
        "p95_latency_seconds": round(_percentile(lats, 95.0) or 0.0, 4),
        "peak_token_usage": round(peak_token_usage, 4),
        "min_kv_headroom_pct": round((1.0 - peak_token_usage) * 100.0, 2),
        "max_running_reqs": max_running,
        "max_waiting_reqs": max_waiting,
        "vram_max_sampled_mb": max(vram_samples) if vram_samples else None,
        "prom_samples_count": len(prom_samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, required=True)
    args = parser.parse_args()

    val_ids = {
        json.loads(l)["record_id"]
        for l in Path("data/manifests/sob_validation_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    }
    ds = load_dataset("interfaze-ai/sob", split="validation")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

    records = []
    for r in ds:
        if r["record_id"] not in val_ids:
            continue
        msgs = build_messages(r["context"], json.loads(r["json_schema"]), r["question"])
        p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        in_tok = len(tokenizer.encode(p_str, add_special_tokens=False))
        records.append({"record_id": r["record_id"], "msgs": msgs, "in_tok": in_tok})

    workloads = build_heterogeneous_workloads(records, per_bucket=100)

    # 5 warm-up requests
    for it in workloads["short"][:5]:
        _send_one(it["msgs"], it["in_tok"], tokenizer)

    out_path = Path("reports/sglang_kv_pressure_benchmark.json")
    data: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"runs": []}

    for wname in ["short", "long"]:
        prompts = [(it["msgs"], it["in_tok"]) for it in workloads[wname]]
        res = run_kv_pressure_workload(args.concurrency, wname, prompts, tokenizer)
        data["runs"] = [
            r for r in data["runs"] if not (r["concurrency"] == args.concurrency and r["workload"] == wname)
        ]
        data["runs"].append(res)
        print(f"C={args.concurrency} {wname}:", json.dumps(res, indent=2))

    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
