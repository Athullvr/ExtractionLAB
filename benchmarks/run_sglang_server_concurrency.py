"""Phase 3C Actual SGLang Server-Side Concurrency Benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

from benchmarks.run_sglang_concurrency import _send_one, run_level
from src.extractor import build_messages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, required=True)
    args = parser.parse_args()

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

    # 5 warm-up requests
    for msgs, in_tok in prompts[:5]:
        _send_one(msgs, in_tok, tokenizer)

    res = run_level(args.concurrency, prompts, tokenizer)
    res["server_max_running_requests"] = args.concurrency

    out_path = Path("reports/sglang_server_concurrency.json")
    data: dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.exists()
        else {"eval_set_fingerprint": fp, "runs": []}
    )
    data["runs"] = [r for r in data["runs"] if r["concurrency"] != args.concurrency]
    data["runs"].append(res)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
