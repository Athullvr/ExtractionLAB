# ExtractionLAB — Phase 3D: KV-Cache & Prefix Caching Evaluation

- **Server**: SGLang `1.0.0`, `Qwen/Qwen2.5-1.5B-Instruct` + `extractionlab` (`artifacts/checkpoint-400`)
- **Fixed Settings**: `float16`, Triton backend, `--context-length 4608`, `--mem-fraction-static 0.70`, `--max-running-requests 4`, client concurrency `4`, `temperature=0.0`, `max_tokens=512`
- **Workload**: `100` records (`eval_set_fingerprint: "7717feca87d04caf"`), `0.5s` `nvidia-smi` polling.
- **Cache Reset**: Server was cleanly restarted between `radix_enabled` (default) and `radix_disabled` (`--disable-radix-cache`).

## Results (`C=4`, Cold vs. Warm Pass)

| Mode & Pass | Success / Errors | Wall Time | Throughput | Input / Output tok/s | P50 Latency | P95 Latency | Max Latency | Max Sampled VRAM |
|---|---|---|---|---|---|---|---|---|
| **Radix Enabled (Cold)** | `100` / `0` | `71.632s` | `1.3960 req/s` | `2,515.77` / `120.46` | `2.6246s` | `4.5353s` | `7.2084s` | `4,494.0 MB` |
| **Radix Enabled (Warm)** | `100` / `0` | `71.868s` | `1.3914 req/s` | `2,507.53` / `120.07` | `2.6397s` | `4.5999s` | `7.3156s` | `4,494.0 MB` |
| **Radix Disabled (Cold)** | `100` / `0` | `75.604s` | `1.3227 req/s` | `2,383.62` / `115.05` | `2.7800s` | `5.1662s` | `7.2312s` | `4,426.0 MB` |
| **Radix Disabled (Warm)** | `100` / `0` | `74.158s` | `1.3485 req/s` | `2,430.09` / `117.29` | `2.7441s` | `4.7162s` | `7.1332s` | `4,426.0 MB` |

## Observations
- RadixAttention enabled achieved slightly higher throughput (`1.391–1.396 req/s` vs `1.323–1.349 req/s`) and lower P50/P95 latency than `--disable-radix-cache`.
- **Why Cold ≈ Warm**: In `interfaze-ai/sob`, each record has a distinct `json_schema` and `question` before the `context`, and `~180K` total input tokens across 100 records exceed the static KV-cache capacity on a 6 GB GPU, so warm-pass reuse is limited to the short system prompt.
