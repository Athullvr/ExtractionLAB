# QLoRA Training Pipeline

## Configuration (`configs/qlora_kaggle.yaml`)
- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct`
- **Quantization**: 4-bit NF4, FP16 compute, double quantization
- **LoRA**: `r=16`, `alpha=32`, `dropout=0.05`, target modules `q_proj, k_proj, v_proj, o_proj`
- **Sequence Length**: `3072` (covers `99.4%` of training examples; oversized examples are explicitly dropped, never silently truncated)
- **Optimization**: `max_steps=400`, micro-batch `1`, gradient accumulation `8`, `lr=2e-4`, cosine scheduler, `5%` warmup (`20` steps), gradient checkpointing, `seed=42`
- **Checkpointing**: `save_strategy="steps"`, `save_steps=100`, `save_total_limit=3`, `eval_strategy="no"` (scheduled Trainer eval disabled to avoid `logits.float()` 9.23 GiB OOM on T4)

## Verified Kaggle T4 Smoke Test
- 1 step + `checkpoint-1` save & integrity validation + fresh Trainer reload + resume to `global_step=2` passed on Tesla T4 (`peak_vram_mb: 6695.9 MB`).
- Full 400-step production run is currently in progress.
