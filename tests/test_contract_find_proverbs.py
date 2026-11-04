"""Contract every find_proverbs implementation must pass (docs/interface.md).

Tests the implementation exported by spreekwoord.matching. To test another one:
    SPREEKWOORD_MATCHER=package.module:function pytest tests/test_contract_find_proverbs.py

The lexicon below is deliberately nonsense words, so it cannot be mistaken for data.
"""
from __future__ import annotations

import importlib
import inspect
import json
import os

import pytest

from spreekwoord.schema import validate_match


def _load_implementation():
    module, _, name = os.environ.get(
        "SPREEKWOORD_MATCHER", "spreekwoord.matching:find_proverbs"
    ).partition(":")
    return getattr(importlib.import_module(module), name)


find_proverbs = _load_implementation()


def row(proverb_id, canonical, variants=()):
    return {
        "proverb_id": proverb_id,
        "canonical_form": canonical,
        "variants": list(variants),
        "paraphrase": "test only",
        "type": "test only",
        "bekendheid": None,
        "regio": None,
        "source": "contract test, not data",
        "licence": "not applicable",
    }


LEXICON = [
    row("p1", "blorp de kwarg", ["blorp een kwarg"]),
    row("p2", "zwiep na vrol"),
    row("p3", "knor zaf", ["knor zaf mil"]),
    row("p4", "één ñuf é"),
]


@pytest.fixture(autouse=True)
def lexicon(use_lexicon):
    use_lexicon(LEXICON)


def pairs(text):
    return [(m["proverb_id"], m["matched_text"]) for m in find_proverbs(text)]


def test_signature_is_a_single_text_argument():
    assert list(inspect.signature(find_proverbs).parameters) == ["text"]


def test_finds_canonical_form():
    text = "Hij zei: blorp de kwarg, en ging."
    assert find_proverbs(text) == [
        {"proverb_id": "p1", "span": [9, 23], "matched_text": "blorp de kwarg"}
    ]


def test_variant_maps_to_its_proverb():
    assert pairs("Toen blorp een kwarg.") == [("p1", "blorp een kwarg")]


@pytest.mark.parametrize("text", ["", "   ", "Hier staat niets bijzonders in."])
def test_no_match_returns_empty_list(text):
    assert find_proverbs(text) == []


def test_every_match_is_valid_and_json_serialisable():
    text = "zwiep na vrol en blorp de kwarg en knor zaf"
    matches = find_proverbs(text)
    assert len(matches) == 3
    for match in matches:
        validate_match(match, text)
    assert json.loads(json.dumps(matches)) == matches


def test_results_are_sorted_by_position():
    text = "knor zaf, zwiep na vrol, blorp de kwarg"
    assert [m["proverb_id"] for m in find_proverbs(text)] == ["p3", "p2", "p1"]


def test_every_occurrence_is_reported():
    text = "zwiep na vrol, zwiep na vrol"
    assert [m["span"] for m in find_proverbs(text)] == [[0, 13], [15, 28]]


def test_offsets_count_characters_not_bytes():
    text = "Café 🙂 één ñuf é."
    [match] = find_proverbs(text)
    assert text[match["span"][0] : match["span"][1]] == "één ñuf é"
    assert match["span"] == [7, 16]


def test_does_not_match_inside_a_longer_word():
    assert find_proverbs("blorp de kwargen") == []
    assert find_proverbs("ontblorp de kwarg") == []


def test_overlapping_forms_of_one_proverb_give_one_match():
    text = "knor zaf mil"
    assert find_proverbs(text) == [
        {"proverb_id": "p3", "span": [0, 12], "matched_text": "knor zaf mil"}
    ]


def test_is_deterministic():
    text = "knor zaf, zwiep na vrol"
    assert find_proverbs(text) == find_proverbs(text)


def test_lexicon_location_comes_from_paths_config(use_lexicon):
    use_lexicon([row("other", "gnurf pel")])
    assert pairs("gnurf pel") == [("other", "gnurf pel")]
    assert find_proverbs("zwiep na vrol") == []


def test_rejects_non_string_input():
    with pytest.raises(TypeError):
        find_proverbs(None)


def test_missing_lexicon_raises_instead_of_matching_nothing(use_lexicon):
    use_lexicon(LEXICON).unlink()
    with pytest.raises(FileNotFoundError):
        find_proverbs("zwiep na vrol")
