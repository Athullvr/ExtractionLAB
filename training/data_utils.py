"""Training-data formatting and explicit sequence-length filtering for QLoRA."""

import json
from typing import Any

from src.extractor import build_messages


def format_training_example(
    document: str,
    schema: dict[str, Any],
    instruction: str,
    target_json: str,
    tokenizer: Any,
) -> dict[str, Any]:
    """Format a single SOB example into chat text and token IDs without truncation."""
    # Validate target JSON before formatting
    json.loads(target_json)
    messages = build_messages(document, schema, instruction)
    messages.append({"role": "assistant", "content": target_json})
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    input_ids = tokenizer.encode(text, add_special_tokens=False)
    return {
        "text": text,
        "input_ids": input_ids,
        "token_length": len(input_ids),
    }


def mask_prompt_labels(
    document: str,
    schema: dict[str, Any],
    instruction: str,
    target_json: str,
    tokenizer: Any,
) -> dict[str, Any]:
    """Format example and mask prompt tokens with -100 so loss is only on assistant target."""
    json.loads(target_json)
    prompt_messages = build_messages(document, schema, instruction)
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    full_messages = prompt_messages + [{"role": "assistant", "content": target_json}]
    full_text = tokenizer.apply_chat_template(full_messages, tokenize=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    prompt_len = len(prompt_ids)
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    return {
        "text": full_text,
        "input_ids": full_ids,
        "labels": labels,
        "prompt_length": prompt_len,
        "token_length": len(full_ids),
    }


def filter_by_max_seq_length(
    examples: list[dict[str, Any]],
    max_seq_length: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Explicitly filter out examples exceeding max_seq_length.

    Never silently truncates target JSON.
    Returns (kept_examples, dropped_record_ids).
    """
    kept: list[dict[str, Any]] = []
    dropped_ids: list[str] = []
    for ex in examples:
        if ex["token_length"] <= max_seq_length:
            kept.append(ex)
        else:
            dropped_ids.append(ex.get("record_id", "unknown"))
    return kept, dropped_ids
