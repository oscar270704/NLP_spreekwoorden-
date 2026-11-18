"""Turn split rows into prompt examples: retrieved candidates, the chat prompt and the columns
the reward functions read (source_text, candidate_ids, source_proverb_ids)."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from spreekwoord import matching
from spreekwoord.prompts import build_messages


def select_candidates(
    rows: Sequence[Mapping[str, Any]], retriever, max_share: float | None = None
) -> list[tuple[list[str], list[str]]]:
    """(source_proverb_ids, candidate_ids) per row, in row order.

    With `max_share`, a proverb is a candidate for at most ceil(max_share * len(rows)) texts; after
    that, the next proverb in the ranking takes its place. In run v7, one proverb was a candidate for
    14 of 100 dev texts and was then used in nearly all of them.
    """
    cap = max(1, math.ceil(max_share * len(rows))) if max_share else None
    used: Counter = Counter()
    selected = []
    for row in rows:
        source_ids = sorted({m["proverb_id"] for m in matching.find_proverbs(row["text"])})
        ranked = retriever.ranked(row["text"], exclude=source_ids)
        if cap is not None:
            ranked = [pid for pid in ranked if used[pid] < cap]
        candidate_ids = ranked[: retriever.top_k]
        used.update(candidate_ids)
        selected.append((source_ids, candidate_ids))
    return selected


def build_examples(
    rows: Sequence[Mapping[str, Any]],
    retriever,
    prompt_settings: Mapping[str, Any],
    max_share: float | None = None,
) -> list[dict[str, Any]]:
    examples = []
    for row, (source_ids, candidate_ids) in zip(rows, select_candidates(rows, retriever, max_share), strict=True):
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
