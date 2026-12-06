# ExtractionLAB Roadmap

- [x] **Phase 1**: Repository setup, `Qwen/Qwen2.5-1.5B-Instruct` verification, baseline pipeline
- [x] **Phase 2**: `interfaze-ai/sob` profiling, leakage-free manifests, relation-category subset
- [x] **Phase 3 / 3.5**: Fixed `n=100` validation baseline, error audit, training-data readiness
- [x] **Phase 4A**: Local QLoRA environment & memory characterization
- [x] **Phase 4B (Safety Gate)**: Kaggle Tesla T4 2-step checkpoint save/reload/resume smoke test (`6,695.9 MB` peak VRAM)
- [x] **Phase 4B (Production)**: Complete 400-step QLoRA pilot (`checkpoint-400`, loss `0.09596`, `8,632s`)
- [ ] **Phase 4B (Evaluation)**: Run paired base-versus-adapter evaluation on deterministic `n=100` set
- [ ] **Phase 5**: Transformers vs. SGLang serving, KV-cache/prefix-cache, and concurrency benchmarks
