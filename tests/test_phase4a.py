"""Automated tests for Phase 4A training-data formatting and truncation policy."""

from training.data_utils import filter_by_max_seq_length, format_training_example


class _DummyTokenizer:
    def apply_chat_template(self, messages, tokenize=False):
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def encode(self, text, add_special_tokens=False):
        return text.split()


def test_format_training_example_preserves_target() -> None:
    tok = _DummyTokenizer()
    res = format_training_example(
        document="Alice works at Acme.",
        schema={"type": "object", "properties": {"name": {"type": "string"}}},
        instruction="Extract name.",
        target_json='{"name": "Alice"}',
        tokenizer=tok,
    )
    assert '{"name": "Alice"}' in res["text"]
    assert res["token_length"] > 0


def test_filter_by_max_seq_length_never_truncates() -> None:
    examples = [
        {"record_id": "ok_1", "token_length": 1500},
        {"record_id": "too_long_1", "token_length": 2500},
    ]
    kept, dropped = filter_by_max_seq_length(examples, max_seq_length=2048)
    assert [e["record_id"] for e in kept] == ["ok_1"]
    assert dropped == ["too_long_1"]
