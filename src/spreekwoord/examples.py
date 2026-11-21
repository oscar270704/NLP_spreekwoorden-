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


CANDIDATE_KEYS = frozenset({"shuffle_candidates", "shuffle_seed", "decoys"})


def candidate_options(config: Mapping[str, Any], split: str) -> dict[str, Any]:
    """Keyword arguments for build_examples from the config's `retrieval` section:

    - `shuffle_candidates: true` shuffles the candidates of each text, with `shuffle_seed` (default
      0) and the text_id, so every model sees the same order. The retriever sorts on the judged fit,
      so without it the best proverb is always number 1 and "take the first" scores perfectly.
    - `decoys: {share, max_fit}` (train split only): for that share of the texts, the last candidate
      is replaced by a proverb from the retrieval pool that the fit judge rated below `max_fit`
      (default: rerank.min_fit), so the policy also meets proverbs that do not fit.
    """
    settings = config.get("retrieval") or {}
    options: dict[str, Any] = {}
    if settings.get("shuffle_candidates"):
        options["shuffle_seed"] = int(settings.get("shuffle_seed", 0))
    decoys = settings.get("decoys")
    if decoys and split == "train":
        unknown = sorted(set(decoys) - {"share", "max_fit"})
        if unknown:
            raise ValueError(f"retrieval.decoys has unknown keys {unknown}")
        share = float(decoys.get("share", 0.0))
        if not 0.0 <= share <= 1.0:
            raise ValueError("retrieval.decoys.share must be between 0 and 1")
        min_fit = (settings.get("rerank") or {}).get("min_fit", 0.5)
        options["decoys"] = {"share": share, "max_fit": float(decoys.get("max_fit", min_fit)),
                             "seed": int(settings.get("shuffle_seed", 0))}
    return options


def _decoy(row: Mapping[str, Any], retriever, candidate_ids: list[str], exclude, settings) -> str | None:
    """A pool proverb the fit judge rated below max_fit for this text; None without a fit table."""
    import random

    table = getattr(retriever, "fit_table", None)
    if table is None or random.Random(f"{settings['seed']}:decoy:{row['text_id']}").random() >= settings["share"]:
        return None
    taken = set(candidate_ids)
    misfits = []
    for pid in retriever.pool(row["text"], exclude):
        judged = table.get(row["text"], pid)
        if pid not in taken and judged is not None and judged < settings["max_fit"]:
            misfits.append(pid)
    return random.Random(f"{settings['seed']}:decoy-pick:{row['text_id']}").choice(misfits) if misfits else None


def build_examples(
    rows: Sequence[Mapping[str, Any]],
    retriever,
    prompt_settings: Mapping[str, Any],
    max_share: float | None = None,
    *,
    shuffle_seed: int | None = None,
    decoys: Mapping[str, Any] | None = None,
    stats: dict | None = None,
) -> list[dict[str, Any]]:
    """candidate_ids are stored in the order the prompt shows them, so "Spreekwoord: 2" (reward mode
    choice) means candidate_ids[1]."""
    import random

    examples, n_decoys = [], 0
    for row, (source_ids, candidate_ids) in zip(rows, select_candidates(rows, retriever, max_share), strict=True):
        candidate_ids = list(candidate_ids)
        if decoys:
            decoy = _decoy(row, retriever, candidate_ids, source_ids, decoys)
            if decoy is not None:
                n_decoys += 1
                if len(candidate_ids) >= retriever.top_k:
                    candidate_ids = candidate_ids[: retriever.top_k - 1]
                candidate_ids.append(decoy)
        if shuffle_seed is not None:
            random.Random(f"{shuffle_seed}:{row['text_id']}").shuffle(candidate_ids)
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
    if stats is not None and decoys:  # only with decoys, so v8/v9 run records stay as they were
        stats["decoys"] = n_decoys
    return examples
