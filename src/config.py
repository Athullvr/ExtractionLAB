"""Configuration loading utilities for ExtractionLab."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml


@dataclass
class ModelConfig:
    name: str
    dtype: str = "float16"
    device_map: str = "auto"
    max_new_tokens: int = 512
    do_sample: bool = False
    temperature: float = 0.0


def load_config(path: str | Path) -> ModelConfig:
    """Load model configuration from a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f) or {}
    model_data = data.get("model", {})
    return ModelConfig(**model_data)
