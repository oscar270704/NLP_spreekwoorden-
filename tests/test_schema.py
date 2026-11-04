from __future__ import annotations

import pytest

from spreekwoord.schema import validate_lexicon_entry, validate_match, validate_split_row

ENTRY = {
    "proverb_id": "p1",
    "canonical_form": "a",
    "variants": [],
    "paraphrase": "b",
    "type": "c",
    "bekendheid": None,
    "regio": None,
    "source": "d",
    "licence": "e",
}
ROW = {"text_id": "t", "text": "x", "persona_id": "p", "topic": "o", "split": "dev"}


def test_valid_records_pass():
    validate_lexicon_entry(ENTRY)
    validate_split_row(ROW)
    validate_match({"proverb_id": "p", "span": [1, 2], "matched_text": "b"}, "abc")


@pytest.mark.parametrize("field", ["source", "licence", "proverb_id"])
def test_lexicon_needs_non_empty_field(field):
    with pytest.raises(ValueError):
        validate_lexicon_entry({**ENTRY, field: " "})


def test_lexicon_rejects_missing_and_extra_fields():
    with pytest.raises(ValueError):
        validate_lexicon_entry({k: v for k, v in ENTRY.items() if k != "regio"})
    with pytest.raises(ValueError):
        validate_lexicon_entry({**ENTRY, "extra": 1})


def test_split_name_is_checked():
    with pytest.raises(ValueError):
        validate_split_row({**ROW, "split": "validation"})


@pytest.mark.parametrize(
    "match",
    [
        {"proverb_id": "p", "span": [2, 1], "matched_text": ""},
        {"proverb_id": "p", "span": [0, 9], "matched_text": "abc"},
        {"proverb_id": "p", "span": (0, 1), "matched_text": "a"},
        {"proverb_id": "p", "span": [0, 1], "matched_text": "z"},
    ],
)
def test_bad_matches_are_rejected(match):
    with pytest.raises(ValueError):
        validate_match(match, "abc")
