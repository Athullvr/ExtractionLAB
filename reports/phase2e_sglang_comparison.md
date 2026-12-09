# ExtractionLAB — Phase 2E Paired Evaluation Comparison (`n=100`)

- **Evaluation Set**: `100` records from `data/manifests/sob_validation_manifest.jsonl` (`interfaze-ai/sob` validation split)
- **Dataset Fingerprint**: `7717feca87d04caf`
- **Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (`6,141 MiB` VRAM)
- **Decoding**: Deterministic (`do_sample=False` / `temperature=0.0`, `max_new_tokens=512`), identical prompt template and strict `parse_and_validate()` parser (no silent JSON repair).

## Aggregate Metrics Comparison

| Metric | Transformers Base (**4-bit NF4**) | Transformers `checkpoint-400` (**4-bit NF4**) | SGLang `1.0.0` `extractionlab` (**FP16**) |
|---|---|---|---|
| **Record Count** | `100` | `100` | `100` |
| **JSON Validity** | `3%` (`0.03`) | `99%` (`0.99`) | `100%` (`1.00`) |
| **Schema Compliance** | `3%` (`0.03`) | `97%` (`0.97`) | `95%` (`0.95`) |
| **Exact Match** | `2%` (`0.02`) | `31%` (`0.31`) | `20%` (`0.20`) |
| **Leaf-Entity Precision** | `0.0300` | `0.7681` | `0.6686` |
| **Leaf-Entity Recall** | `0.0289` | `0.7623` | `0.6666` |
| **Leaf-Entity F1** | `0.0294` | `0.7629` | `0.6638` |
| **Null Accuracy** | `100%` (`1.00`) | `100%` (`1.00`) | `100%` (`1.00`) |
| **Avg Latency** | `2.354s` | `2.729s` | `1.828s` |
| **P50 Latency** | `2.083s` | `2.626s` | `1.734s` |
| **P95 Latency** | `3.739s` | `4.037s` | `2.865s` |
| **Throughput** | `0.425 req/s` | `0.366 req/s` | `0.547 req/s` |
| **Avg Input / Output Tokens** | `1,802.11` / `91.34` | `1,802.11` / `68.00` | `1,802.11` / `86.69` |
| **VRAM** | `1,455.00 MB` *(PyTorch allocated)* | `1,472.18 MB` *(PyTorch allocated)* | `4,474.00 MB` *(`nvidia-smi`)* |

## Methodology & Known Limitations
- **Precision Difference**: Transformers evaluations used **4-bit NF4** (matching QLoRA training quantization), whereas SGLang served the LoRA adapter over an **FP16** base model (`--attention-backend triton`, `--context-length 4608`, `--mem-fraction-static 0.70`, `--max-running-requests 1`). Differences in accuracy and latency cannot be attributed solely to the inference engine.
- **VRAM Measurement Difference**: Transformers reports `torch.cuda.max_memory_allocated()` (PyTorch peak allocated VRAM), while SGLang reports `nvidia-smi` total process VRAM (`4,220 MB` before → `4,474 MB` after).
- **Privacy**: No raw document text, extracted entities, or per-record predictions are included in this summary.
