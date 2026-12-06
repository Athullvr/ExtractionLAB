# ExtractionLab — Phase 1 Baseline Report

## Configuration & Environment
- **Model ID**: `Qwen/Qwen2.5-1.5B-Instruct`
- **Precision**: `float16` (`device_map: auto`)
- **Decoding Settings**: `do_sample: false`, `temperature: 0.0`, `max_new_tokens: 512`
- **GPU**: `NVIDIA GeForce RTX 4050 Laptop GPU` (`6141 MiB` VRAM, Driver `615.78.08`)
- **Software Versions**: Python `3.14.8`, PyTorch `2.15.0+cu132`, Transformers `5.26.0`, Accelerate `1.16.0`

## Measurement Methodology
- Evaluated on 5 manually curated examples in `data/baseline_examples.json` (`n=5`).
- Latency measured per request around `model.generate()` using `time.perf_counter()`.
- Peak GPU memory measured via `torch.cuda.max_memory_allocated()` after `torch.cuda.reset_peak_memory_stats()`.
- Raw model output is parsed with `json.loads` and validated against JSON Schema (`jsonschema.validate`) without silent repair.

## Results (`n=5`)
- **JSON Validity Rate**: `1.0` (5/5)
- **Schema Compliance Rate**: `1.0` (5/5)
- **Exact Match Accuracy**: `1.0` (5/5)
- **Per-Field Accuracy**: `1.0` across all 13 fields
- **Average Latency**: `0.930s`
- **Preliminary P50 Latency**: `0.771s` *(preliminary — `n=5` is too small for reliable tail-latency conclusions)*
- **Preliminary P95 Latency**: `1.531s` *(preliminary — `n=5` is too small for reliable tail-latency conclusions)*
- **Average Input Tokens**: `200.6`
- **Average Output Tokens**: `39.8`
- **Peak GPU Memory**: `2969.05 MB`
