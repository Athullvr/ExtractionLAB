# ExtractionLab — Phase 4A: QLoRA Environment & Smoke Test Report

## 1. Isolated Training Environment (`.venv_train`)
- **Location**: `/home/athulvr/Projects/EVALBenchmark/.venv_train` (inference `.venv` untouched).
- **Disk Space**: `316 GB` available on `/home/athulvr/Projects/EVALBenchmark` (installed with `TMPDIR` in workspace to avoid `/tmp` tmpfs quota).
- **Versions**:
  - Python: `3.14.8`
  - PyTorch: `2.15.0+cu132` (`cuda_available: true`, CUDA `13.2`)
  - Transformers: `5.26.0`
  - PEFT: `0.22.0`
  - bitsandbytes: `0.50.2`

## 2. Compatibility & GPU Memory Smoke Test (`RTX 4050`, 6141 MiB / 5.72 GiB usable)
- **4-bit NF4 + LoRA (`r=16`, `q_proj,k_proj,v_proj,o_proj`) + Gradient Checkpointing**:
  - Trainable params: `4,358,144` / `892,974,592`
  - **`max_seq_length = 2048`**: **OOM** during `loss.backward()` (`peak_allocated: 5410.73 MB`, `peak_reserved: 5632.0 MB`).
  - **`max_seq_length = 1536`**: **PASSED** (`losses: [2.3327, 2.3431]`, `step_time: 3.126s`, `peak_allocated: 5261.37 MB`, `peak_reserved: 5656.0 MB`).
  - **Checkpoint Save & Reload**: **PASSED** (`PeftModel.from_pretrained` succeeded).

## 3. Readiness Conclusion
- The QLoRA stack works end-to-end on the RTX 4050 up to `max_seq_length = 1536`, which drops ~75% of SOB training examples (since SOB P50 is `1,801` tokens).
- Full-coverage SOB training (`max_seq_length = 3072`) requires a 16–24 GB cloud GPU (e.g., L4/A10G).
