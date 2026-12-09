# ExtractionLAB — Phase 3F: KV-Cache Instrumentation Audit

## 1. Current Server & Version
- **Installed Version**: `sglang 1.0.0`
- **Current `/metrics` Endpoint**: Returned `HTTP 404` (`{"detail":"Not Found"}`) because `--enable-metrics` was not passed to the running server.
- **Supported Flag**: `--enable-metrics` ("Enable log prometheus metrics") is supported in `sglang 1.0.0` and requires a server restart to activate.

## 2. Available vs. Unavailable Measurements (Pre-Restart)
- Because `--enable-metrics` is currently disabled, Prometheus metrics (`sglang:token_usage`, `sglang:cache_hit_rate`, `sglang:prompt_tokens_total`, `sglang:generation_tokens_total`, running/waiting request counts, TTFT/latency histograms) are **not** exposed on `/metrics`.
- Actual free/used/evictable KV-cache token counts cannot be read until the server is restarted with `--enable-metrics` and `/metrics` is scraped.

## 3. Proposed Safe Test Matrix (6 GB RTX 4050)
- **Restart Required**: Relaunch SGLang with `--enable-metrics` (keeping `float16`, Triton backend, `--context-length 4608`, `--mem-fraction-static 0.70`, `extractionlab=artifacts/checkpoint-400`).
- **Safe Pressure Levels** (avoiding GPU OOM):
  - `C=2` (`--max-running-requests 2`) on `short` (`<=1499`) vs `long` (`2101–4096`)
  - `C=4` (`--max-running-requests 4`) on `short` vs `long`
  - `C=6` (`--max-running-requests 6`) only if `C=4` on `long` shows adequate KV-cache headroom and zero errors/eviction thrashing.
