# ExtractionLAB

Reproducible structured-information extraction, QLoRA fine-tuning, and inference serving benchmarking for `Qwen/Qwen2.5-1.5B-Instruct` on the Structured Output Benchmark (`interfaze-ai/sob`).

- **GitHub**: [Athullvr/ExtractionLAB](https://github.com/Athullvr/ExtractionLAB)
- **Hugging Face Model**: [athulvroffical/ExtractionLab-1.5B](https://huggingface.co/athulvroffical/ExtractionLab-1.5B)
- **Hugging Face Dataset**: [athulvroffical/ExtractionLab-SOB](https://huggingface.co/datasets/athulvroffical/ExtractionLab-SOB)

## Overview
ExtractionLAB investigates whether parameter-efficient fine-tuning (4-bit NF4 QLoRA) improves structured JSON extraction reliability on a 1.5B instruction model, and how the resulting adapter behaves under sequential, concurrent, and prefix-cached serving.

## Pipeline Status
```mermaid
flowchart LR
    A["interfaze-ai/sob (MIT)"] --> B["Deduplication & Manifests (Completed)"]
    B --> C["Baseline & Paired Eval n=100 (Completed)"]
    B --> D["QLoRA 400-Step Kaggle T4 (Completed)"]
    D --> E["SGLang Baseline & Concurrency 3A-3C (Completed)"]
    E --> F["SGLang Prefix Caching 3D (Completed)"]
```

## Model & Dataset Configuration
- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct`
- **Dataset**: `interfaze-ai/sob` (MIT License) — cleaned (`seed=42`, `0` cross-split overlap): `train` `15,767`, `validation` `1,916`, official `test` `5,000` (preserved untouched)
- **QLoRA Training**: 4-bit NF4, LoRA `r=16`, `alpha=32`, `dropout=0.05`, `q_proj, k_proj, v_proj, o_proj`, `max_seq_length=3072`, `400` steps (micro-batch `1`, grad accum `8`, `lr=2e-4`), Kaggle NVIDIA Tesla T4, training loss `0.09596`, `checkpoint-400`

## Paired Model Quality Evaluation (`n=100`, Fingerprint `7717feca87d04caf`)
Evaluated on the same 100 validation records in identical order (`do_sample=False`, `max_new_tokens=512`, strict `json.loads` without silent fence stripping):

| Metric | Base NF4 | Base FP16 *(historical)* | Adapter NF4 (`checkpoint-400`) |
|---|---|---|---|
| **JSON Validity** | `3%` | `98%` | `99%` |
| **Schema Validity** | `3%` | `94%` | `97%` |
| **Exact Match** | `2%` | `18%` | `31%` |
| **Leaf-Entity F1** | `0.0294` | `0.6562` | `0.7629` |
| **Null Accuracy** | `100%` | `100%` | `100%` |

- **Qualifications**: Base NF4 vs. Adapter NF4 is the direct same-configuration fine-tuning comparison; historical Base FP16 used a different quantization configuration. Base NF4's low strict JSON validity is associated with Markdown-fenced JSON responses (which are not silently repaired). Exact match remains modest at `31%` on this 100-record validation subset.

## SGLang Infrastructure Benchmarks (Local Lenovo LOQ, RTX 4050 6 GB VRAM)
Served `Qwen/Qwen2.5-1.5B-Instruct` + `extractionlab` (`checkpoint-400`) via SGLang `1.0.0` (`float16`, Triton backend, `--context-length 4608`, `--mem-fraction-static 0.70`) on the `100`-record workload (`7717feca87d04caf`). VRAM figures are sampled GPU-wide `nvidia-smi` observations.

- **Phase 3A — Sequential Serving** ([phase3a_sglang_baseline.md](reports/phase3a_sglang_baseline.md)): `100/100` succeeded (`5` warm-ups excluded), `0.5049 req/s`, mean `1.9655s`, P50 `1.8006s`, P95 `3.1408s`, `4,474 MB` VRAM.
- **Phase 3B — Client Concurrency (`--max-running-requests 1`)** ([phase3b_concurrency.md](reports/phase3b_concurrency.md)): `C=1`: `0.5041 req/s`, `C=2`: `0.5031 req/s`, `C=4`: `0.5032 req/s` (demonstrated server-side queuing).
- **Phase 3C — Server-Side Concurrency** ([phase3c_server_concurrency.md](reports/phase3c_server_concurrency.md)): `C=1`: `0.5041 req/s`, `C=2`: `0.8627 req/s`, `C=4`: `1.3863 req/s` (`~2.75x` aggregate throughput vs. `C=1`, `0` errors).
- **Phase 3D — RadixAttention / Prefix Caching (`C=4`)** ([phase3d_prefix_cache.md](reports/phase3d_prefix_cache.md)):
  - Radix Enabled: Cold `1.3960 req/s` (P50 `2.6246s`, P95 `4.5353s`) | Warm `1.3914 req/s` (P50 `2.6397s`, P95 `4.5999s`)
  - Radix Disabled: Cold `1.3227 req/s` (P50 `2.7800s`, P95 `5.1662s`) | Warm `1.3485 req/s` (P50 `2.7441s`, P95 `4.7162s`)
  - *Interpretation*: Cold and warm results are nearly identical because schema and question content vary before the document context, limiting reusable prefix overlap.
- **Paired Precision Comparison**: [phase2e_sglang_comparison.md](reports/phase2e_sglang_comparison.md)

## Repository Structure
- `src/` — extraction pipeline and config loader
- `configs/` — baseline, QLoRA, and SGLang configs
- `data/` — SOB profiling, manifest preparation, relation subset, and long-context suite
- `evaluation/` — metrics, normalization, and manifest validation
- `training/` — prompt masking, smoke tests, Colab/Kaggle QLoRA trainers
- `benchmarks/` — paired evaluation, SGLang baseline, concurrency, and prefix-cache scripts
- `reports/` — markdown benchmark summaries (raw evaluation JSON, private datasets, and model weights are excluded from Git)
- `tests/` — automated unit tests (`27` passing)

## Reproducibility
```bash
.venv/bin/pytest -v
python3 data/prepare_sob.py
```

## Limitations
- `31%` exact match on `n=100` validation records; not a production-ready extraction system.
- `interfaze-ai/sob` does not provide gold `(subject, predicate, object)` relation triples; relation-triple metrics in `evaluation/relation_metrics.py` are experimental.
- License: Apache-2.0 ([LICENSE](LICENSE))
