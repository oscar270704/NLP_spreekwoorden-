"""Turn split rows into prompt examples: retrieved candidates, the chat prompt and the columns
the reward functions read (source_text, candidate_ids, source_proverb_ids)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from spreekwoord import matching
from spreekwoord.prompts import build_messages


def build_examples(
    rows: Sequence[Mapping[str, Any]], retriever, prompt_settings: Mapping[str, Any]
) -> list[dict[str, Any]]:
    examples = []
    for row in rows:
        source_ids = sorted({m["proverb_id"] for m in matching.find_proverbs(row["text"])})
        candidate_ids = retriever.retrieve(row["text"], exclude=source_ids)
        candidates = [retriever.entry(pid) for pid in candidate_ids]
        examples.append(
            {
                "prompt": build_messages(row["text"], candidates, prompt_settings),
                "text_id": row["text_id"],
                "source_text": row["text"],
                "candidate_ids": candidate_ids,
                "source_proverb_ids": source_ids,
            }
        )
    return examples
