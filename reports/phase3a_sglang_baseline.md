# ExtractionLAB — Phase 3A: SGLang Baseline Serving Benchmark

## Configuration & Environment
- **Server**: SGLang `1.0.0`, `Qwen/Qwen2.5-1.5B-Instruct` + `extractionlab` (`artifacts/checkpoint-400`)
- **Precision & Backend**: `float16`, Triton attention backend (`--attention-backend triton`), `--context-length 4608`, `--mem-fraction-static 0.70`, `--max-running-requests 1`
- **GPU**: `NVIDIA GeForce RTX 4050 Laptop GPU` (`6,141 MiB` VRAM)
- **Dataset**: `100` records (`eval_set_fingerprint: "7717feca87d04caf"`), deterministic (`temperature=0.0`, `max_tokens=512`)
- **Warm-up Policy**: `5` sequential warm-up requests excluded from aggregate metrics.
- **Latency Methodology**: End-to-end client-side HTTP latency (`time.perf_counter()`), including JSON serialization and HTTP round-trip.

## Measured Results (`n=100`, sequential)
- **Successful / Errors**: `100` / `0`
- **Mean Latency**: `1.9655s`
- **P50 Latency**: `1.8006s`
- **P95 Latency**: `3.1408s`
- **Requests / sec**: `0.5049 req/s`
- **Input / Output Tokens / sec**: `909.80` / `43.77 tok/s`
- **Mean Input / Output Tokens**: `1,802.11` / `86.69`
- **GPU VRAM (`nvidia-smi` total GPU memory)**: `4,474.0 MB` before, `4,474.0 MB` peak, `4,474.0 MB` after.
