# ExtractionLAB — Phase 3F: KV-Cache Capacity and Pressure

## Configuration & Metric Definitions
- **Server**: SGLang `1.0.0`, `Qwen/Qwen2.5-1.5B-Instruct` + `extractionlab` (`checkpoint-400`), `float16`, Triton backend, `--context-length 4608`, `--mem-fraction-static 0.70`, `--enable-metrics`.
- **Prometheus Metrics (`0.5s` polling)**:
  - `sglang:token_usage`: Fraction of static KV-cache pool in use (`0.0–1.0`).
  - `sglang:num_running_reqs` / `sglang:num_waiting_reqs`: Active and queued requests.
- **GPU VRAM**: `nvidia-smi` GPU-wide `memory.used` (`0.5s` polling), distinct from `sglang:token_usage`.

## Results (`100` requests per run, `0` errors)

| Concurrency & Workload | Wall Time | Throughput | Input / Output tok/s | P50 Latency | P95 Latency | Peak `token_usage` | Min KV Headroom | Max Running / Waiting | Max Sampled VRAM |
|---|---|---|---|---|---|---|---|---|---|
| **C=2 Short** | `101.438s` | `0.9858 req/s` | `1,279.00` / `80.54` | `1.7535s` | `3.9605s` | `0.10` | `90.0%` | `2` / `0` | `4,384.0 MB` |
| **C=2 Long** | `144.038s` | `0.6943 req/s` | `1,672.56` / `71.18` | `2.5919s` | `5.4863s` | `0.23` | `77.0%` | `2` / `0` | `4,460.0 MB` |
| **C=4 Short** | `61.159s` | `1.6351 req/s` | `2,121.34` / `134.27` | `2.0458s` | `4.8886s` | `0.19` | `81.0%` | `4` / `0` | `4,452.0 MB` |
| **C=4 Long** | `92.653s` | `1.0793 req/s` | `2,600.18` / `110.57` | `3.1946s` | `7.3289s` | `0.38` | `62.0%` | `4` / `0` | `4,458.0 MB` |
| **C=6 Short** | `72.783s` | `1.3739 req/s` | `1,782.56` / `112.72` | `3.7136s` | `8.7357s` | `0.28` | `72.0%` | `6` / `0` | `4,452.0 MB` |
| **C=6 Long** | `115.522s` | `0.8656 req/s` | `2,085.44` / `89.47` | `5.9885s` | `12.3079s` | `0.52` | `48.0%` | `6` / `0` | `4,458.0 MB` |

## C=6 Safety Gate & Key Observations
- **C=6 Gate**: `C=4 Long` passed all criteria (`0` errors, `max_waiting_reqs=0`, `62.0% >= 30%` KV-cache headroom), so `C=6` was executed safely (`0` errors, `48.0%` min KV headroom).
- **Optimal Operating Point**: `C=4` achieved peak throughput (`1.6351 req/s` short, `1.0793 req/s` long). At `C=6`, throughput **decreased** and P50/P95 latency rose sharply, indicating compute/memory-bandwidth saturation on the RTX 4050 rather than KV-cache exhaustion.
