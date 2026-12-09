# ExtractionLAB — Phase 3E: Heterogeneous Workload Benchmark

## Hypothesis & Methodology
- **Objective**: Measure how prompt-length variation (`short`, `medium`, `long`, and deterministically interleaved `mixed`) affects SGLang throughput, latency, and tail latency at fixed concurrency (`C=4`, `--max-running-requests 4`).
- **Server**: SGLang `1.0.0`, `Qwen/Qwen2.5-1.5B-Instruct` + `extractionlab` (`checkpoint-400`), `float16`, Triton backend, `--context-length 4608`, `--mem-fraction-static 0.70`, `temperature=0.0`, `max_tokens=512`.
- **Warm-up**: `5` requests excluded prior to measurement.
- **Bucket Boundaries** (from cleaned SOB `validation` split, all `input_tokens + 512 <= 4608`):
  - `short`: `<= 1,499` input tokens (`100` records, `fingerprint: d8efd84e26faedec`, mean `1,297.40`)
  - `medium`: `1,500–2,100` input tokens (`100` records, `fingerprint: 305e7ef3fbcd151e`, mean `1,751.96`)
  - `long`: `2,101–4,096` input tokens (`100` records, `fingerprint: fff7ec52d5080bb2`, mean `2,409.13`)
  - `mixed`: `100` records deterministically round-robin interleaved (`34` short, `33` medium, `33` long; `fingerprint: 82aa303dbe5055a1`, mean `1,814.36`)
- **VRAM Monitoring**: `nvidia-smi` GPU-wide `memory.used` polled every `0.5s`.

## Results (`C=4`, `100` requests per workload, `0` errors)

| Workload | Mean Input Tokens | Wall Time | Throughput | Input / Output tok/s | P50 Latency | P95 Latency | Max Latency | Max Sampled VRAM |
|---|---|---|---|---|---|---|---|---|
| **Short** | `1,297.40` | `61.600s` | `1.6234 req/s` | `2,106.16` / `133.31` | `2.1163s` | `4.9345s` | `6.8541s` | `4,426.0 MB` |
| **Medium** | `1,751.96` | `78.303s` | `1.2771 req/s` | `2,237.41` / `118.18` | `2.6643s` | `4.6130s` | `11.7602s` | `4,426.0 MB` |
| **Long** | `2,409.13` | `91.898s` | `1.0882 req/s` | `2,621.51` / `111.48` | `3.1770s` | `7.2272s` | `14.2930s` | `4,428.0 MB` |
| **Mixed** | `1,814.36` | `78.552s` | `1.2730 req/s` | `2,309.77` / `119.40` | `2.6211s` | `5.7048s` | `11.6228s` | `4,428.0 MB` |

## Interpretation & Limitations
- **Homogeneous scaling**: Request throughput scales inversely with prompt length (`1.6234 → 1.2771 → 1.0882 req/s`), while input token throughput increases (`2,106 → 2,622 tok/s`) as longer prefills amortize per-step overhead.
- **Mixed vs. Medium**: `mixed` (`1,814.36` mean input tokens) closely matches `medium` (`1,751.96` mean input tokens) in wall time (`78.55s` vs `78.30s`) and throughput (`1.2730` vs `1.2771 req/s`), but exhibits higher P95 tail latency (`5.7048s` vs `4.6130s`) due to co-scheduled `long` requests.
- **Limitations**: TTFT/TPOT were not separately instrumented; VRAM is GPU-wide `0.5s` polled.

## Reproduction
```bash
PYTHONPATH=. HF_HUB_OFFLINE=1 .venv/bin/python3 benchmarks/run_sglang_heterogeneous.py
```
