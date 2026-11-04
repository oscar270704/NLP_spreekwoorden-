"""Exact-match stand-in for find_proverbs, so both work streams can build on the interface.

Not for results: it finds verbatim, case-sensitive forms only and so misses most real usage.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from spreekwoord.paths import load_paths
from spreekwoord.schema import validate_lexicon_entry


def load_lexicon(path: Path) -> list[dict]:
    """Read and validate a lexicon. A missing or malformed file raises instead of matching nothing."""
    entries = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            entry = json.loads(line)
            try:
                validate_lexicon_entry(entry)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            if entry["proverb_id"] in seen:
                raise ValueError(f"{path}:{number}: duplicate proverb_id {entry['proverb_id']!r}")
            seen.add(entry["proverb_id"])
            entries.append(entry)
    return entries


def _spans_for(forms: list[str], text: str) -> list[list[int]]:
    """All occurrences of any form as whole words; the longest wins where forms overlap."""
    candidates = {
        match.span()
        for form in forms
        for match in re.finditer(rf"(?<!\w){re.escape(form)}(?!\w)", text)
    }
    spans: list[list[int]] = []
    for start, end in sorted(candidates, key=lambda s: (s[0] - s[1], s[0])):
        if all(end <= kept_start or start >= kept_end for kept_start, kept_end in spans):
            spans.append([start, end])
    return spans


def find_proverbs(text: str) -> list[dict]:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    matches = [
        {"proverb_id": entry["proverb_id"], "span": span, "matched_text": text[span[0] : span[1]]}
        for entry in load_lexicon(load_paths()["lexicon"])
        for span in _spans_for([entry["canonical_form"], *entry["variants"]], text)
    ]
    return sorted(matches, key=lambda m: (m["span"], m["proverb_id"]))
