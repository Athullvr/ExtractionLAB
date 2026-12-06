# ExtractionLab — Phase 2 Audit & Phase 3 Validation Report

## 1. Phase 2 Audit
- **Split Integrity**: Re-running `data/prepare_sob.py` (`seed=42`) deterministically produced `train_clean=15,767`, `validation_clean=1,916`, `test_official=5,000` with `0` cross-split context overlap.
- **Relation Subset Validity**: `build_relation_subset.py` derives relation categories (`person_role`, `entity_date`, `organization_location`, `person_organization`, `entity_monetary`) from `interfaze-ai/sob` schema/field names (`derived_from_sob_schema_fields`). These are **not** explicit ground-truth `(subject, predicate, object)` triples; `relation_metrics.py` is retained for experimental triple scoring, while leaf-entity P/R/F1 is used for SOB.
- **Note**: In `build_relation_subset.py`, `test` reports `total_clean: 4951` because `allowed_ids` deduplicated by `record_id` set, whereas `sob_test_manifest.jsonl` preserves all `5,000` official test rows.

## 2. Phase 3 Validation Baseline (`n=25`, `Qwen/Qwen2.5-1.5B-Instruct`, `float16`)
- **JSON Validity Rate**: `0.96` (24/25)
- **Schema Compliance Rate**: `0.96` (24/25)
- **Exact Match Accuracy**: `0.24` (6/25) — vs `1.0` on the 5-example synthetic baseline (not directly comparable due to SOB's nested schemas and 1,743 avg input tokens).
- **Average Leaf-Entity F1**: `0.7304`
- **Average Null Accuracy**: `1.0`
- **Average Latency / Throughput**: `2.134s` (`P50: 1.802s`, `P95: 2.659s`), `0.4686 req/s`
- **Average Tokens**: `1742.92` input, `94.12` output
- **Peak GPU Memory**: `3177.68 MB`

## 3. Error Analysis (`n=25`)
- `incorrect_entity_or_value`: `18`
- `invalid_json`: `1`
- `incorrect_date_or_number`: `1`
- Full raw failure samples saved in `reports/phase3_validation_results.json`.
