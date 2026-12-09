# ExtractionLAB — Phase 3B: Controlled SGLang Concurrency Benchmark

## Configuration
- **Server**: SGLang `1.0.0`, `Qwen/Qwen2.5-1.5B-Instruct` + `extractionlab` (`artifacts/checkpoint-400`)
- **Settings**: `float16`, Triton backend, `--context-length 4608`, `--mem-fraction-static 0.70`, `--max-running-requests 1`
- **Workload**: `100` records (`eval_set_fingerprint: "7717feca87d04caf"`), `temperature=0.0`, `max_tokens=512`
- **VRAM Monitoring**: `nvidia-smi` GPU-wide `memory.used` polled every `0.5s` (not continuous sub-millisecond peak).

## Results (`C=1, 2, 4`)

| Concurrency | Success / Errors | Wall Time | Throughput | Input / Output tok/s | P50 Latency | P95 Latency | Max Latency | Max Sampled VRAM |
|---|---|---|---|---|---|---|---|---|
| **1** | `100` / `0` | `198.389s` | `0.5041 req/s` | `908.37` / `43.70` | `1.8659s` | `3.1384s` | `4.5655s` | `4,474.0 MB` |
| **2** | `100` / `0` | `198.777s` | `0.5031 req/s` | `906.60` / `43.61` | `3.8102s` | `5.6718s` | `6.2593s` | `4,474.0 MB` |
| **4** | `100` / `0` | `198.747s` | `0.5032 req/s` | `906.74` / `43.62` | `7.8306s` | `9.8265s` | `10.8946s` | `4,474.0 MB` |

## Observations
- Because the server was launched with `--max-running-requests 1`, concurrent client requests queued server-side: aggregate throughput remained `~0.503 req/s` while per-request P50 latency scaled linearly (`1.87s` → `3.81s` → `7.83s`).
- Zero errors or OOMs occurred across all 300 requests.
