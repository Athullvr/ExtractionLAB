# ExtractionLAB

Reproducible structured-information extraction, QLoRA fine-tuning, and inference serving benchmarking for `Qwen/Qwen2.5-1.5B-Instruct` on the Structured Output Benchmark (`interfaze-ai/sob`).

- **GitHub**: [Athullvr/ExtractionLAB](https://github.com/Athullvr/ExtractionLAB)
- **Hugging Face Model**: [athulvroffical/ExtractionLab-1.5B](https://huggingface.co/athulvroffical/ExtractionLab-1.5B)
- **Hugging Face Dataset**: [athulvroffical/ExtractionLab-SOB](https://huggingface.co/datasets/athulvroffical/ExtractionLab-SOB)

## Problem Statement & Why It Matters
Small instruction-tuned language models often produce syntactically valid JSON that still fails schema constraints or selects incorrect entities in multi-hop documents. ExtractionLAB studies **extraction reliability** (JSON validity, schema compliance, leaf-entity F1, exact match) alongside **inference and serving behavior** (latency, throughput, VRAM, and KV-cache reuse).

## Research Objectives
1. Establish a leakage-free, reproducible baseline on `interfaze-ai/sob`.
2. Evaluate whether 4-bit NF4 QLoRA improves structured extraction accuracy without degrading JSON/schema validity.
3. Benchmark Transformers vs. SGLang serving (prefix caching, continuous batching, concurrency) on the resulting model.

## Architecture & Pipeline Status
```mermaid
flowchart LR
    A["interfaze-ai/sob (MIT)"] --> B["Deduplication & Manifests (Completed)"]
    B --> C["Baseline Eval n=100 (Completed)"]
    B --> D["QLoRA Smoke Test T4 (Completed)"]
    D --> E["QLoRA 400-Step Pilot (Completed)"]
    E --> F["Paired Base vs Adapter Eval (Pending)"]
    F --> G["Transformers vs SGLang Benchmarks (Planned)"]
```

## Dataset & Evaluation Methodology
- **Source**: `interfaze-ai/sob` (MIT License).
- **Cleaned Manifests (`seed=42`)**: `train` (`15,767`), `validation` (`1,916`), `test` (`5,000` official preserved untouched). Zero document-level context overlap across splits.
- **Metrics**: JSON validity (no silent repair), JSON Schema compliance, exact match, leaf-entity P/R/F1, and null accuracy. See [docs/evaluation.md](docs/evaluation.md).

## Base Model & QLoRA Configuration
- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct` (`float16` baseline; `NF4` 4-bit for QLoRA)
- **LoRA**: `r=16`, `alpha=32`, `dropout=0.05`, `q_proj, k_proj, v_proj, o_proj`
- **Training**: `max_seq_length=3072`, `max_steps=400`, micro-batch `1`, grad accum `8`, `lr=2e-4`, cosine scheduler, `5%` warmup (`20` steps), `seed=42`. See [docs/training.md](docs/training.md).

## Baseline Evaluation Results (Fixed `n=100` Validation Split)
Measured on `Qwen/Qwen2.5-1.5B-Instruct` (`float16`, deterministic `do_sample=false`):

| Metric | Value |
|---|---|
| JSON Validity | `98%` |
| Schema Validity | `94%` |
| Exact Match | `18%` |
| Leaf-Entity F1 | `0.6562` |
| Null Accuracy | `100%` |
| Avg / P50 / P95 Latency | `1.970s` / `1.792s` / `2.791s` |
| Throughput | `0.5076 req/s` |
| Avg Input / Output Tokens | `1,802.11` / `86.94` |
| Peak VRAM | `3,287.17 MB` |

## Current Training Status
- **Completed**: 400/400 optimizer steps on Kaggle NVIDIA Tesla T4 (`8,632` seconds / ~2h24m, `seq_len=3072`, Trainer-reported training loss `0.09596`).
- **Checkpoint Verified**: `checkpoint-400` (`global_step=400`, `adapter_model.safetensors`).
- **Pending Evaluation**: Post-training evaluation failed because the original baseline-ID file was unavailable on Kaggle; a new deterministic 100-record evaluation set has been prepared, and paired base-versus-adapter evaluation is pending. No accuracy improvement is claimed until paired evaluation completes.

## Planned Inference Experiments
Paired `n=100` (`7717feca87d04caf`) evaluation of `checkpoint-400` is complete on both Transformers (4-bit NF4: `99%` JSON validity, `97%` schema compliance, `31%` exact match, `0.7629` leaf F1) and SGLang `1.0.0` (FP16, Triton backend, `context_length=4608`: `100%` JSON validity, `95%` schema compliance, `20%` exact match, `0.6638` leaf F1, `1.828s` avg latency, `4,474 MB` `nvidia-smi` VRAM). Because precision (NF4 vs FP16) and VRAM measurement methods differ, this is not an apples-to-apples engine comparison. See [docs/inference-benchmarking.md](docs/inference-benchmarking.md).

## Repository Structure
- `src/` — extraction pipeline and config loader
- `configs/` — baseline, QLoRA (local/Colab/Kaggle), and SGLang cloud configs
- `data/` — SOB profiling, manifest preparation, relation subset, and long-context suite
- `evaluation/` — metrics, normalization, and manifest validation
- `training/` — prompt masking, smoke tests, Colab/Kaggle QLoRA trainers
- `benchmarks/` — baseline and SOB validation runners
- `tests/` — automated unit tests (`27` passing)
- `docs/` — architecture, evaluation, training, inference, and roadmap

## Reproducibility
```bash
# Run automated tests
.venv/bin/pytest -v

# Reproduce cleaned SOB manifests
python3 data/prepare_sob.py

# Run Kaggle QLoRA smoke test & 400-step pilot
PYTHONPATH=. python3 training/kaggle_train.py --config configs/qlora_kaggle.yaml --smoke-test
PYTHONPATH=. python3 training/kaggle_train.py --config configs/qlora_kaggle.yaml --max-steps 400 --resume-from-checkpoint auto
```

## Hardware & Software Requirements
- **Inference**: Python `>=3.10`, PyTorch, Transformers, `>=4 GB` VRAM (`float16`).
- **QLoRA Training (`seq_len=3072`)**: `>=15 GB` VRAM (e.g., Kaggle Tesla T4), `peft`, `bitsandbytes`, `accelerate`, `datasets`.

## Limitations & Known Issues
- `interfaze-ai/sob` does not provide gold `(subject, predicate, object)` relation triples; relation-triple metrics in `evaluation/relation_metrics.py` are experimental.
- Local 6 GB VRAM RTX 4050 OOMs at `seq_len=2048` during QLoRA backward pass; Kaggle Tesla T4 is used for `seq_len=3072`.

## Roadmap
See [docs/roadmap.md](docs/roadmap.md).

## References & Acknowledgements
- `Qwen/Qwen2.5-1.5B-Instruct` (Alibaba Cloud)
- `interfaze-ai/sob` (InterfazeAI, MIT License)
- License: Apache-2.0 ([LICENSE](LICENSE))
