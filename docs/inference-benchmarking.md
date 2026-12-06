# Inference & Serving Benchmarking (Planned)

## Objectives
Compare `Qwen/Qwen2.5-1.5B-Instruct` (base and QLoRA fine-tuned) across:
- **Transformers** (baseline deterministic decoding)
- **SGLang** (RadixAttention prefix-cache reuse, continuous batching, concurrent requests)

## Measurements
- Latency (Avg, P50, P95), throughput (req/s, tok/s), peak VRAM, and JSON/schema validity under concurrency.
- Local 6 GB RTX 4050 SGLang installation hit `/tmp` tmpfs quota; cloud-GPU configuration is prepared in `configs/sglang_cloud.yaml` (L4/A10G, Python 3.12, `mem_fraction_static: 0.80`).
