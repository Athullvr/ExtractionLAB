# Inference & Serving Benchmarking (Planned)

## Objectives
Compare `Qwen/Qwen2.5-1.5B-Instruct` (base and QLoRA fine-tuned) across:
- **Transformers** (baseline deterministic decoding)
- **SGLang** (RadixAttention prefix-cache reuse, continuous batching, concurrent requests)

## Measurements
- Latency (Avg, P50, P95), throughput (req/s, tok/s), peak VRAM, and JSON/schema validity under concurrency.
- **Paired `n=100` (`7717feca87d04caf`) Sequential Results (`checkpoint-400`)**:
  - **SGLang `1.0.0` (FP16, Triton backend, `context_length=4608`)**: JSON validity `100%`, schema compliance `95%`, exact match `20%`, leaf F1 `0.6638`, avg latency `1.828s` (P50 `1.734s`, P95 `2.865s`), throughput `0.547 req/s`, VRAM `4,474 MB` (`nvidia-smi`).
  - **Transformers (4-bit NF4)**: JSON validity `99%`, schema compliance `97%`, exact match `31%`, leaf F1 `0.7629`, avg latency `2.729s` (P50 `2.626s`, P95 `4.037s`), PyTorch allocated VRAM `1,472.18 MB`.
  - *Note*: Precision (FP16 vs NF4) and VRAM measurement methods (`nvidia-smi` vs `torch.cuda.max_memory_allocated`) differ; this is not an apples-to-apples engine comparison.
