"""Validators for the formats in docs/interface.md. Violations raise ValueError."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

LEXICON_FIELDS = frozenset(
    {
        "proverb_id",
        "canonical_form",
        "variants",
        "paraphrase",
        "type",
        "bekendheid",
        "regio",
        "source",
        "licence",
    }
)
SPLIT_FIELDS = frozenset({"text_id", "text", "persona_id", "topic", "split"})
SPLIT_NAMES = frozenset({"train", "dev", "test"})
MATCH_FIELDS = frozenset({"proverb_id", "span", "matched_text"})


def _check_fields(record: Mapping[str, Any], expected: frozenset[str], kind: str) -> None:
    if not isinstance(record, Mapping):
        raise ValueError(f"{kind}: expected an object, got {type(record).__name__}")
    if record.keys() != expected:
        missing = sorted(expected - record.keys())
        extra = sorted(record.keys() - expected)
        raise ValueError(f"{kind}: missing fields {missing}, unexpected fields {extra}")


def _check_text(record: Mapping[str, Any], fields: tuple[str, ...], kind: str) -> None:
    for field in fields:
        value = record[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{kind}: {field} must be a non-empty string")


def validate_lexicon_entry(entry: Mapping[str, Any]) -> None:
    """Check one lexicon row. The value domains of bekendheid and regio are still open."""
    _check_fields(entry, LEXICON_FIELDS, "lexicon entry")
    _check_text(
        entry,
        ("proverb_id", "canonical_form", "paraphrase", "type", "source", "licence"),
        "lexicon entry",
    )
    variants = entry["variants"]
    if not isinstance(variants, list) or not all(
        isinstance(v, str) and v.strip() for v in variants
    ):
        raise ValueError("lexicon entry: variants must be a list of non-empty strings")


def validate_split_row(row: Mapping[str, Any]) -> None:
    _check_fields(row, SPLIT_FIELDS, "split row")
    _check_text(row, ("text_id", "text", "persona_id", "topic"), "split row")
    if row["split"] not in SPLIT_NAMES:
        raise ValueError(f"split row: split must be one of {sorted(SPLIT_NAMES)}")


def validate_match(match: Mapping[str, Any], text: str) -> None:
    """Check one find_proverbs result against the text it was found in."""
    _check_fields(match, MATCH_FIELDS, "match")
    _check_text(match, ("proverb_id",), "match")
    span = match["span"]
    if (
        not isinstance(span, list)
        or len(span) != 2
        or not all(type(i) is int for i in span)
        or not 0 <= span[0] < span[1] <= len(text)
    ):
        raise ValueError(f"match: invalid span {span!r} for text of length {len(text)}")
    if match["matched_text"] != text[span[0] : span[1]]:
        raise ValueError("match: matched_text must equal text[start:end]")
