# ExtractionLAB

**Structured Information Extraction, QLoRA Fine-Tuning, and LLM Inference Benchmarking**

ExtractionLAB is an experimental study of structured information extraction and LLM inference serving using a fine-tuned 1.5B parameter language model.

The project combines QLoRA fine-tuning, reproducible model evaluation, and inference-serving experiments using `Qwen2.5-1.5B-Instruct`, the Structured Output Benchmark (SOB), and SGLang.

The objective is to investigate two connected questions:

1. Can a small instruction-tuned model be fine-tuned to produce more reliable structured extraction outputs?
2. How does that model behave when served under different inference workloads and resource constraints?

The experiments cover extraction quality, JSON validity, schema compliance, concurrency, prefix caching, heterogeneous prompt lengths, and KV-cache utilization.

---

## Project Overview

| Area | Work Completed |
|---|---|
| **Model** | `Qwen2.5-1.5B-Instruct` |
| **Fine-tuning** | QLoRA with NF4 |
| **Dataset** | Structured Output Benchmark (SOB) |
| **Evaluation** | Strict paired base-versus-adapter evaluation |
| **Serving** | SGLang 1.0.0 |
| **Hardware** | NVIDIA RTX 4050 Laptop GPU, 6 GB |
| **Inference experiments** | Phases 3A–3F |
| **Test suite** | 31 passing tests |

---

## 1. Model Training

Base model: [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

The model was fine-tuned using QLoRA with NF4 quantization.

| Configuration | Value |
|---|---|
| **Quantization** | NF4 |
| **LoRA rank** | 16 |
| **LoRA alpha** | 32 |
| **LoRA dropout** | 0.05 |
| **Target modules** | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| **Maximum sequence length** | 3072 |
| **Training steps** | 400 |
| **Micro-batch size** | 1 |
| **Gradient accumulation** | 8 |
| **Learning rate** | `2e-4` |
| **Scheduler** | Cosine |
| **Warmup** | 5% |
| **Weight decay** | 0.1 |
| **Gradient checkpointing** | Enabled |

Training was performed on a Kaggle NVIDIA Tesla T4 GPU.

### Training Results
- **Completed steps**: 400/400
- **Training duration**: approximately 2 hours 24 minutes
- **Final trainer loss**: `0.09596`
- **Completed adapter checkpoint**: `checkpoint-400`

The adapter weights are maintained separately and are not committed to this Git repository.

---

## 2. Dataset

The project uses the [Structured Output Benchmark (SOB)](https://huggingface.co/datasets/interfaze-ai/sob), originally published by Interfaze AI.

A deterministic dataset preparation pipeline created document-level splits using seed `42`.

| Split | Records |
|---|---|
| **Train** | 15,767 |
| **Validation** | 1,916 |
| **Official test** | 5,000 |
| **Total** | 22,683 |

Dataset integrity checks confirmed zero document-level context overlap across the constructed splits. The official test split was kept untouched.

The project focuses on structured extraction metrics:
- JSON validity
- Schema validity
- Exact match
- Leaf entity precision
- Leaf entity recall
- Leaf entity F1
- Null accuracy

Relation-triple evaluation remains experimental because the main relation subset does not provide gold subject-predicate-object triples.

Dataset details: [`ExtractionLab-SOB`](https://huggingface.co/datasets/athulvroffical/ExtractionLab-SOB)

---

## 3. Paired Extraction Evaluation

A paired evaluation compared the base model and fine-tuned adapter on the same 100 validation records (`eval_set_fingerprint: "7717feca87d04caf"`).

Both configurations used identical record IDs and ordering, prompt template, parser, and generation configuration.

### Base NF4 vs. Fine-Tuned Adapter NF4

| Metric | Base NF4 | Adapter NF4 |
|---|---|---|
| **JSON validity** | 3% | 99% |
| **Schema validity** | 3% | 97% |
| **Exact match** | 2% | 31% |
| **Leaf precision** | 0.0300 | 0.7681 |
| **Leaf recall** | 0.0289 | 0.7623 |
| **Leaf F1** | 0.0294 | 0.7629 |
| **Null accuracy** | 100% | 100% |
| **Mean latency** | 2.354s | 2.729s |
| **P50 latency** | 2.083s | 2.626s |
| **P95 latency** | 3.739s | 4.037s |

**What worked:**
- JSON validity increased from 3% to 99%.
- Schema validity increased from 3% to 97%.
- Exact match increased from 2% to 31%.
- Leaf F1 increased from 0.0294 to 0.7629.

**What did not work as well:**
- Exact match remained at 31%, leaving substantial room for improvement.
- Mean latency increased from 2.354s to 2.729s.
- The base NF4 model frequently returned JSON inside Markdown fences. The strict parser intentionally did not strip fences or repair malformed outputs, contributing to its low JSON-validity score.

### Historical FP16 Reference

| Metric | Base FP16 |
|---|---|
| **JSON validity** | 98% |
| **Schema validity** | 94% |
| **Exact match** | 18% |
| **Leaf F1** | 0.6562 |
| **Mean latency** | 1.970s |
| **P95 latency** | 2.791s |

This is a historical reference, not a directly equivalent quantization comparison. Differences between FP16 and NF4 cannot be attributed solely to fine-tuning.

> **Evaluation limitation**: The reported paired comparison uses 100 validation records, not the official 5,000-record test set. These results should not be interpreted as state-of-the-art performance or generalization guarantees.

---

## 4. Inference Serving with SGLang

The fine-tuned adapter was served using [SGLang](https://github.com/sgl-project/sglang).

| Component | Configuration |
|---|---|
| **Serving framework** | SGLang 1.0.0 |
| **Base model** | `Qwen2.5-1.5B-Instruct` |
| **LoRA adapter** | `extractionlab` |
| **Precision** | FP16 |
| **Attention backend** | Triton |
| **Context length** | 4608 |
| **Static memory fraction** | 0.70 |
| **GPU** | NVIDIA RTX 4050 Laptop (6 GB) |

The serving environment used a separate Python 3.12 virtual environment.

---

## 5. Inference Benchmark Results

### Phase 3A — Single-Request Baseline
100 measured requests, 5 warm-up requests excluded.

| Metric | Result |
|---|---|
| **Successful requests** | 100/100 |
| **Mean latency** | 1.9655s |
| **P50 latency** | 1.8006s |
| **P95 latency** | 3.1408s |
| **Throughput** | 0.5049 req/s |
| **Input throughput** | 909.80 tok/s |
| **Output throughput** | 43.77 tok/s |
| **Sampled GPU memory** | 4,474 MB |

### Phase 3B — Client-Side Concurrency (`--max-running-requests 1`)

| Client Concurrency | Throughput |
|---|---|
| **1** | 0.5041 req/s |
| **2** | 0.5031 req/s |
| **4** | 0.5032 req/s |

Increasing concurrent client requests does not increase server-side execution concurrency when server concurrency is restricted; requests experience queueing.

### Phase 3C — Server-Side Concurrency

| Server Concurrency | Wall Time | Throughput | P50 Latency | P95 Latency |
|---|---|---|---|---|
| **1** | 198.389s | 0.5041 req/s | 1.866s | 3.138s |
| **2** | 115.917s | 0.8627 req/s | 2.223s | 3.516s |
| **4** | 72.137s | 1.3863 req/s | 2.680s | 4.625s |

At concurrency 4, throughput increased ~2.75x compared with concurrency 1, wall time decreased ~64%, and all workloads completed with zero errors.

### Phase 3D — RadixAttention Prefix Caching (`C=4`)

| Configuration | Wall Time | Throughput | P50 Latency |
|---|---|---|---|
| **Enabled, cold** | 71.632s | 1.3960 req/s | 2.625s |
| **Enabled, warm** | 71.868s | 1.3914 req/s | 2.640s |
| **Disabled, cold** | 75.604s | 1.3227 req/s | 2.780s |
| **Disabled, warm** | 74.158s | 1.3485 req/s | 2.744s |

Cold and warm RadixAttention results were nearly identical because unique schema and question content appeared before the context, limiting reusable prefix overlap.

### Phase 3E — Heterogeneous Prompt-Length Workloads (`C=4`)

| Workload | Mean Input Tokens | Wall Time | Throughput | P50 Latency | P95 Latency |
|---|---|---|---|---|---|
| **Short** | 1,297.40 | 61.600s | 1.6234 req/s | 2.116s | 4.935s |
| **Medium** | 1,751.96 | 78.303s | 1.2771 req/s | 2.664s | 4.613s |
| **Long** | 2,409.13 | 91.898s | 1.0882 req/s | 3.177s | 7.227s |
| **Mixed** | 1,814.36 | 78.552s | 1.2730 req/s | 2.621s | 5.705s |

### Phase 3F — KV-Cache Capacity and Pressure

| Concurrency | Workload | Throughput | P50 Latency | P95 Latency | Peak Token Usage | Min KV Headroom |
|---|---|---|---|---|---|---|
| **2** | Short | 0.9858 req/s | 1.754s | 3.961s | 0.10 | 90% |
| **2** | Long | 0.6943 req/s | 2.592s | 5.486s | 0.23 | 77% |
| **4** | Short | 1.6351 req/s | 2.046s | 4.889s | 0.19 | 81% |
| **4** | Long | 1.0793 req/s | 3.195s | 7.329s | 0.38 | 62% |
| **6** | Short | 1.3739 req/s | 3.714s | 8.736s | 0.28 | 72% |
| **6** | Long | 0.8656 req/s | 5.989s | 12.308s | 0.52 | 48% |

`C=4` was the best tested operating point for request throughput across both short and long workloads. At `C=6`, throughput decreased (~16% short, ~20% long) while 48% KV-cache headroom remained, suggesting compute or memory-bandwidth constraints.

---

## 6. Overall Benchmark Observations

| Experiment | Result | Interpretation |
|---|---|---|
| **QLoRA fine-tuning** | Leaf F1 improved from `0.0294` to `0.7629` in paired NF4 evaluation | Fine-tuning substantially improved extraction quality |
| **Client concurrency** | Throughput remained nearly constant | Client parallelism alone did not improve server execution throughput |
| **Server concurrency** | `C4` achieved `~2.75x` `C1` throughput | Server-side concurrency improved aggregate throughput |
| **Prefix caching** | Cold and warm results nearly identical | Limited reusable prefix overlap in this workload |
| **Heterogeneous prompts** | Longer prompts reduced request throughput | Prompt length affects serving efficiency |
| **KV-cache pressure** | `C6` was slower than `C4` | More concurrency did not necessarily improve performance |

---

## 7. Reproducibility and Methodology

- Fixed evaluation records and deterministic workload construction.
- Documented prompt templates and generation parameters; warm-up requests excluded.
- Client-side and server-side concurrency distinguished explicitly.
- Prometheus metrics used where available; GPU memory sampled using `nvidia-smi` at 0.5s intervals.
- Raw benchmark JSON kept out of Git; focused tests for benchmark construction and metric aggregation (`31` passing).

### Measurement Limitations
- Extraction evaluation used a 100-record validation subset.
- TTFT and TPOT were not separately instrumented in the completed phases.
- GPU-wide memory observations sampled at 0.5-second intervals may miss transient peaks.
- No production-readiness or state-of-the-art claim is made.

---

## 8. Repository Structure

```text
ExtractionLAB/
├── benchmarks/
│   ├── run_sglang_benchmark.py
│   ├── run_sglang_concurrency.py
│   ├── run_sglang_server_concurrency.py
│   ├── run_sglang_prefix_cache.py
│   ├── run_sglang_heterogeneous.py
│   └── run_sglang_kv_pressure.py
├── reports/
│   ├── phase2e_sglang_comparison.md
│   ├── phase3a_sglang_baseline.md
│   ├── phase3b_concurrency.md
│   ├── phase3c_server_concurrency.md
│   ├── phase3d_prefix_cache.md
│   ├── phase3e_heterogeneous_workload.md
│   ├── phase3f_instrumentation_audit.md
│   └── phase3f_kv_pressure.md
└── tests/
```

---

## 9. Future Experimental Directions
- Separating prefill and decode performance (TTFT and TPOT).
- Investigating continuous batching, scheduling, and KV-cache allocation/eviction behavior.
- Exploring inference optimizations under constrained GPU memory and security implications of shared inference infrastructure.

## References
- [Qwen2.5](https://github.com/QwenLM/Qwen2.5)
- [SGLang](https://github.com/sgl-project/sglang)
- [Structured Output Benchmark](https://huggingface.co/datasets/interfaze-ai/sob)
- [ExtractionLab-1.5B](https://huggingface.co/athulvroffical/ExtractionLab-1.5B)
- [ExtractionLab-SOB](https://huggingface.co/datasets/athulvroffical/ExtractionLab-SOB)
