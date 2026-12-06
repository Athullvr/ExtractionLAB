# Evaluation Methodology

## Dataset & Splits
- Source: `interfaze-ai/sob` (MIT License).
- Cleaned manifests (`seed=42`): `train` (`15,767`), `validation` (`1,916`), `test` (`5,000` official preserved untouched).
- Zero document-level context overlap across splits.

## Metrics
- **JSON Validity Rate**: `json.loads()` without silent repair.
- **Schema Compliance Rate**: `jsonschema.validate()` against the record's `json_schema`.
- **Exact Match Accuracy**: Exact dictionary equality with `ground_truth`.
- **Leaf-Entity P/R/F1**: Flattened dotted-path leaf comparison with whitespace/numeric normalization.
- **Null Accuracy**: Exact preservation of `null` values.
- **Relation-Triple Metrics**: Experimental (`relation_metrics.py`); `interfaze-ai/sob` does not provide gold `(subject, predicate, object)` triples.

## Fixed 100-Sample Validation Baseline (`Qwen/Qwen2.5-1.5B-Instruct`, `float16`)
- JSON validity: `98%` | Schema validity: `94%` | Exact match: `18%`
- Leaf-entity F1: `0.6562` | Null accuracy: `100%`
- Avg latency: `1.970s` (P50: `1.792s`, P95: `2.791s`) | Throughput: `0.5076 req/s`
- Avg tokens: `1,802.11` input, `86.94` output | Peak VRAM: `3,287.17 MB`
