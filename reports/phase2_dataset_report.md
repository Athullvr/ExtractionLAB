# ExtractionLab — Phase 2: SOB Dataset Inspection & Relation Subset

## 1. Official Dataset Source & License
- **Repository**: `interfaze-ai/sob` (`https://huggingface.co/datasets/interfaze-ai/sob`)
- **Code**: `https://github.com/InterfazeAI/sob`
- **License**: `MIT` (permissive; allows redistribution and derived subsets with attribution)
- **Configs**: `default` (text: `train` 17,699; `validation` 1,966; `test` 5,000), `image`, `audio`.

## 2. Profiling Summary (`default` config)
- **Invalid Ground-Truth JSON**: `0` across all splits.
- **Nested Object Rate**: `70.79%` (train), `70.19%` (validation), `71.32%` (test).
- **Null Leaf Rate**: `0.01%` (train), `0.00%` (validation/test).
- **Document Length (chars)**: P50 `~5,564`, P95 `~8,386`, max `17,763`.
- **Cross-Split Context Overlap (raw)**: `train∩val = 284`, `train∩test = 340`, `val∩test = 34`.

## 3. Leakage-Free Splits & Relation Subset
- Deduplicated `train` (`15,767`) and `validation` (`1,916`) against `test` (`5,000` official preserved) with `seed=42`, achieving **0** cross-split context overlap.
- **Relation-focused subset** (derived from schema/field inspection, no invented triples):
  - `train`: `14,245` | `validation`: `1,674` | `test`: `4,300`
  - Categories: `person_role`, `entity_date`, `organization_location`, `person_organization`, `entity_monetary`.
