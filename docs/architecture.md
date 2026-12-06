# ExtractionLAB Architecture

```mermaid
flowchart LR
    A["interfaze-ai/sob (MIT)"] --> B["Deduplication & Manifests (Completed)"]
    B --> C["Baseline Eval n=100 (Completed)"]
    B --> D["QLoRA Smoke Test T4 (Completed)"]
    D --> E["QLoRA 400-Step Pilot (Completed)"]
    E --> F["Paired Base vs Adapter Eval (Pending)"]
    F --> G["Transformers vs SGLang Benchmarks (Planned)"]
```

## Components
- `src/`: Configuration loader (`config.py`) and deterministic Transformers extraction pipeline (`extractor.py`).
- `data/`: SOB profiling (`profile_sob.py`), leakage-free manifest generation (`prepare_sob.py`), relation-category filtering (`build_relation_subset.py`), and synthetic long-context stress suite (`long_context_suite.py`).
- `evaluation/`: Exact-match, JSON/schema compliance (`metrics.py`), leaf-entity P/R/F1 & null accuracy (`relation_metrics.py`), and manifest leakage checks (`dataset_validation.py`).
- `training/`: Assistant-only label masking (`data_utils.py`) and Kaggle/Colab QLoRA pipelines (`kaggle_train.py`, `colab_train.py`).
- `benchmarks/`: Baseline and SOB validation runners (`run_baseline.py`, `run_sob_validation.py`).
