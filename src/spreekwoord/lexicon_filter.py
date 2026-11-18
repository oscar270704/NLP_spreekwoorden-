"""Which lexicon entries retrieval may propose and the reward may credit.

The lexicon itself is Person A's data and is never edited here. `lexicon_filter` in configs/train.yaml
only leaves entries out of this run:

    lexicon_filter:
      min_form_words: 2        # forms like "Honger" match ordinary words, not a proverb
      exclude_ids: [p5121]     # entries found to be no proverb, see `run.py audit-lexicon`

Without the section nothing is left out, so older configs behave as before.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

_WORD = re.compile(r"\w+", re.UNICODE)
_OPTIONAL = re.compile(r"\(([^()]*)\)")


def display_form(form: str) -> str:
    """One readable version of a lexicon form, for the prompt.

    "De appel valt niet ver van de stam/boom" -> "De appel valt niet ver van de stam"
    "Een harde dobber (zijn/worden)"          -> "Een harde dobber zijn"
    "x / y"                                    -> "x"
    Run v7 copied "stam/boom" and "kok/saus" into its rewrites because the prompt showed the raw form.
    """
    first = re.split(r"\s+/\s+", form)[0]
    first = _OPTIONAL.sub(lambda m: m.group(1).split("/")[0], first)
    words = [word.split("/")[0] if "/" in word else word for word in first.split()]
    return " ".join(w for w in words if w)


def describe(proverb_id: str, entries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """A proverb id with its readable form and meaning, for output files people read."""
    entry = entries.get(proverb_id)
    if entry is None:
        return {"proverb_id": proverb_id, "form": None, "paraphrase": None}
    return {"proverb_id": proverb_id, "form": display_form(entry["canonical_form"]), "paraphrase": entry["paraphrase"]}


def form_words(form: str) -> int:
    return len(_WORD.findall(display_form(form)))


def settings_from(config: Mapping[str, Any] | None) -> dict[str, Any]:
    section = dict((config or {}).get("lexicon_filter") or {})
    unknown = sorted(set(section) - {"min_form_words", "exclude_ids"})
    if unknown:
        raise ValueError(f"lexicon_filter has unknown keys {unknown}")
    return {
        "min_form_words": int(section.get("min_form_words") or 0),
        "exclude_ids": frozenset(section.get("exclude_ids") or ()),
    }


def ignored_ids(lexicon: Iterable[Mapping[str, Any]], config: Mapping[str, Any] | None) -> frozenset[str]:
    """Ids left out of this run: listed in exclude_ids, or whose canonical form is too short."""
    settings = settings_from(config)
    ids = set(settings["exclude_ids"])
    minimum = settings["min_form_words"]
    for entry in lexicon:
        if minimum and form_words(entry["canonical_form"]) < minimum:
            ids.add(entry["proverb_id"])
    return frozenset(ids)


def kept_entries(lexicon: Iterable[Mapping[str, Any]], config: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    entries = list(lexicon)
    ignored = ignored_ids(entries, config)
    return [entry for entry in entries if entry["proverb_id"] not in ignored]
