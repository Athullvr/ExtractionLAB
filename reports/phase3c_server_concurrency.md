# ExtractionLAB — Phase 3C: Actual SGLang Server-Side Concurrency

- **Server**: SGLang `1.0.0`, `Qwen/Qwen2.5-1.5B-Instruct` + `extractionlab` (`artifacts/checkpoint-400`)
- **Fixed Settings**: `float16`, Triton backend, `--context-length 4608`, `--mem-fraction-static 0.70`, `temperature=0.0`, `max_tokens=512`
- **Workload**: `100` records (`eval_set_fingerprint: "7717feca87d04caf"`), `5` warm-up requests excluded per run, `0.5s` `nvidia-smi` polling.
- **Distinction from Phase 3B**: Phase 3B held `--max-running-requests 1` fixed (client requests queued); Phase 3C scales `--max-running-requests` (`1 → 2 → 4`) to match client concurrency.

## Results

| Server `--max-running-requests` & Client Concurrency | Success / Errors | Wall Time | Throughput | Input / Output tok/s | P50 Latency | P95 Latency | Max Latency | Max Sampled VRAM |
|---|---|---|---|---|---|---|---|---|
| **1** *(Phase 3B ref)* | `100` / `0` | `198.389s` | `0.5041 req/s` | `908.37` / `43.70` | `1.8659s` | `3.1384s` | `4.5655s` | `4,474.0 MB` |
| **2** | `100` / `0` | `115.917s` | `0.8627 req/s` | `1,554.65` / `74.47` | `2.2233s` | `3.5157s` | `5.5498s` | `4,496.0 MB` |
| **4** | `100` / `0` | `72.137s` | `1.3863 req/s` | `2,498.18` / `119.62` | `2.6800s` | `4.6247s` | `7.3433s` | `4,494.0 MB` |

## Observations
- Increasing `--max-running-requests` from `1 → 2 → 4` increased aggregate throughput **2.75×** (`0.5041 → 1.3863 req/s`) and reduced total wall-clock time from `198.4s` to `72.1s` with **0 errors** and nearly flat GPU VRAM (`~4,474–4,496 MB`).
