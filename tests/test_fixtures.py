"""Checks on the hand-written stubs in tests/fixtures/. Skipped until they exist."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from spreekwoord.matching import find_proverbs
from spreekwoord.schema import validate_lexicon_entry, validate_split_row

FIXTURES = Path(__file__).parent / "fixtures"
STUB_LEXICON = FIXTURES / "stub_lexicon.jsonl"
STUB_TEXTS = FIXTURES / "stub_texts.jsonl"
STUB_TEXTS_META = FIXTURES / "stub_texts.jsonl.meta.yaml"


def rows(path: Path) -> list[dict]:
    if not path.exists():
        pytest.skip(f"{path.name} has not been written yet")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_stub_lexicon_follows_schema():
    for entry in rows(STUB_LEXICON):
        validate_lexicon_entry(entry)


def test_stub_texts_follow_schema():
    for row in rows(STUB_TEXTS):
        validate_split_row(row)


def test_stub_texts_record_source_and_licence():
    rows(STUB_TEXTS)
    meta = yaml.safe_load(STUB_TEXTS_META.read_text(encoding="utf-8"))
    assert meta["source"] and meta["licence"]


def test_matcher_finds_every_stub_form(use_lexicon):
    entries = rows(STUB_LEXICON)
    use_lexicon(entries)
    for entry in entries:
        for form in [entry["canonical_form"], *entry["variants"]]:
            assert entry["proverb_id"] in {m["proverb_id"] for m in find_proverbs(form)}
