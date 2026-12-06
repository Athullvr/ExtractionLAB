"""Synthetic long-context stress test generator (separate from official SOB)."""

import json
from pathlib import Path
from typing import Any


FILLER_SENTENCE = (
    "Quarterly operational logs indicate nominal throughput across regional nodes "
    "with standard latency variance and routine maintenance windows scheduled. "
)


def _pad_text(target_chars: int) -> str:
    repeats = max(1, target_chars // len(FILLER_SENTENCE) + 1)
    return (FILLER_SENTENCE * repeats)[:target_chars]


def build_long_context_suite(
    context_lengths: list[int] | None = None,
    out_path: str | Path = "data/long_context_stress_suite.json",
) -> list[dict[str, Any]]:
    """Generate synthetic long-context extraction cases for needle-in-haystack testing."""
    lengths = context_lengths or [2000, 4000, 8000]
    schema = {
        "type": "object",
        "properties": {
            "person": {"type": "string"},
            "organization": {"type": "string"},
            "role": {"type": "string"},
        },
        "required": ["person", "organization", "role"],
        "additionalProperties": False,
    }
    cases: list[dict[str, Any]] = []

    for length in lengths:
        needle = "Dr. Elena Vance serves as Principal Architect at Helios Compute Corp."
        distractor = "Earlier records mention Jordan Lee was an intern at Apex Retail in 2019."
        expected = {
            "person": "Dr. Elena Vance",
            "organization": "Helios Compute Corp.",
            "role": "Principal Architect",
        }

        for position in ["beginning", "middle", "end", "distractors", "distributed"]:
            if position == "beginning":
                doc = f"{needle} {_pad_text(length)}"
            elif position == "middle":
                half = _pad_text(length // 2)
                doc = f"{half} {needle} {half}"
            elif position == "end":
                doc = f"{_pad_text(length)} {needle}"
            elif position == "distractors":
                half = _pad_text(length // 2)
                doc = f"{distractor} {half} {needle} {distractor}"
            else:  # distributed
                third = _pad_text(length // 3)
                doc = (
                    f"Dr. Elena Vance joined the team. {third} "
                    f"She works at Helios Compute Corp. {third} "
                    f"Her official title is Principal Architect."
                )

            cases.append(
                {
                    "id": f"lc_{length}_{position}",
                    "synthetic": True,
                    "target_length_chars": length,
                    "position": position,
                    "instruction": "Extract the person, organization, and role of the Principal Architect.",
                    "document": doc,
                    "schema": schema,
                    "expected": expected,
                }
            )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2)
    return cases


if __name__ == "__main__":
    suite = build_long_context_suite()
    print(f"Generated {len(suite)} synthetic long-context cases.")
