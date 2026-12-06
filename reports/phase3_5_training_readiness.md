# ExtractionLab — Phase 3.5 Training-Data Readiness Report

## 1. Integrity & Leakage Checks
- **Cleaned Train Manifest**: `15,767` examples (`data/manifests/sob_train_manifest.jsonl`).
- **Cross-Split ID Overlap**: `0` with `validation`, `0` with `test`.
- **Invalid Target JSONs**: `0` / `15,767`.
- **Invalid JSON Schemas**: `0` / `15,767`.

## 2. Token-Length Distribution (Full Chat Prompt + Target, `n=1000` sample)
- **Min**: `550` tokens
- **P50**: `1,801` tokens
- **P95**: `2,539` tokens
- **Max**: `3,777` tokens
- **Exceeding `2048` tokens**: `24.2%`
- **Exceeding `3072` tokens**: `0.6%`
- **Exceeding `4096` tokens**: `0.0%`

## 3. Sequence-Length Policy
- Recommended `max_seq_length: 3072` with `gradient_checkpointing: true` and `per_device_train_batch_size: 1`, covering **99.4%** of training examples without silent truncation.
