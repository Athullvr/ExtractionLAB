"""Minimal structured-information extraction pipeline."""

from dataclasses import dataclass
import json
import time
from typing import Any

import jsonschema
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import ModelConfig


@dataclass
class ExtractionResult:
    raw_response: str
    parsed_json: dict[str, Any] | list[Any] | None
    is_valid_json: bool
    is_schema_valid: bool
    duration_seconds: float
    input_tokens: int
    output_tokens: int
    schema_error: str | None = None


def parse_and_validate(
    raw_response: str, schema: dict[str, Any]
) -> tuple[dict[str, Any] | list[Any] | None, bool, bool, str | None]:
    """Parse raw model output as JSON and validate against a JSON Schema.

    Does not silently repair invalid JSON.
    """
    try:
        parsed = json.loads(raw_response.strip())
    except json.JSONDecodeError as e:
        return None, False, False, f"JSONDecodeError: {e}"

    try:
        jsonschema.validate(instance=parsed, schema=schema)
        return parsed, True, True, None
    except jsonschema.ValidationError as e:
        return parsed, True, False, f"ValidationError: {e.message}"


def build_messages(
    document: str, schema: dict[str, Any], instruction: str
) -> list[dict[str, str]]:
    """Build chat messages for structured extraction."""
    system_prompt = (
        "You are a precise structured information extraction system. "
        "Extract information from the document according to the instruction and "
        "return ONLY a valid JSON object matching the provided JSON schema. "
        "Do not include markdown code fences or any extra text."
    )
    user_prompt = (
        f"Instruction: {instruction}\n\n"
        f"JSON Schema:\n{json.dumps(schema, indent=2)}\n\n"
        f"Document:\n{document}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class BaselineExtractor:
    """Transformers-based baseline extractor."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(config.dtype, torch.float16)

        self.tokenizer = AutoTokenizer.from_pretrained(config.name)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.name,
            dtype=torch_dtype,
            device_map=config.device_map,
        )
        self.model.eval()

    def extract(
        self, document: str, schema: dict[str, Any], instruction: str
    ) -> ExtractionResult:
        """Run deterministic structured extraction on a single document."""
        messages = build_messages(document, schema, instruction)
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_tokens = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.config.max_new_tokens,
            "do_sample": self.config.do_sample,
        }
        if self.config.do_sample:
            gen_kwargs["temperature"] = self.config.temperature

        start = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        duration = time.perf_counter() - start

        generated_ids = outputs[0][input_tokens:]
        output_tokens = int(generated_ids.shape[0])
        raw_response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        parsed, is_valid_json, is_schema_valid, schema_error = parse_and_validate(
            raw_response, schema
        )

        return ExtractionResult(
            raw_response=raw_response,
            parsed_json=parsed,
            is_valid_json=is_valid_json,
            is_schema_valid=is_schema_valid,
            duration_seconds=duration,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            schema_error=schema_error,
        )
