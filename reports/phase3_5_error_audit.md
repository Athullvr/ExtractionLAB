# ExtractionLab — Phase 3.5 Validation Error Audit (`n=25`)

## 1. Error Distribution (`n=25`)
- **Total Evaluated**: `25`
- **Exact Matches**: `6` (`24%`)
- **Unique Failed Records**: `19` (`76%`)
- **Total Error Instances**: `20` *(1 record exhibited both `incorrect_entity_or_value` and `incorrect_date_or_number`)*:
  - **Wrong entity selected / multi-hop reasoning failure**: `18` instances (`incorrect_entity_or_value`)
  - **Incorrect date or number**: `1` instance (`incorrect_date_or_number`)
  - **JSON or schema failure**: `1` instance (`invalid_json`)
  - **Entity omitted / missing fields**: `0`
  - **Unsupported or hallucinated fields**: `0`

## 2. Key Findings
- **JSON syntax & schema compliance** are already high (`96%`, 24/25) with deterministic decoding (`do_sample: false`).
- **Primary bottleneck**: Multi-hop entity selection and nested-field value accuracy (`0.24` exact match, `0.7304` leaf-entity F1), where the 1.5B base model selects a distractor entity or misassociates a nested attribute.
- **Implication for Phase 4**: Fine-tuning (QLoRA) should focus on improving multi-hop entity-to-schema-field alignment rather than basic JSON formatting.
