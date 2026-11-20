"""Rule 5: configs/data_sources.yaml records the source and licence of all data."""
from __future__ import annotations

import yaml

from spreekwoord.paths import REPO_ROOT
from spreekwoord.provenance import data_source_problems, load_data_sources


def test_every_section_and_field_exists():
    sources = load_data_sources()
    assert set(sources["lexicon"]) >= {"site", "url", "licence"}
    assert set(sources["input_texts"]) >= {"generator", "model", "licence"}


def test_recorded_text_generator_is_the_configured_model():
    # The split texts come from configs/texts_claude.yaml (written by Claude), no longer from fietje.
    config = yaml.safe_load((REPO_ROOT / "configs" / "texts_claude.yaml").read_text(encoding="utf-8"))
    assert load_data_sources()["input_texts"]["model"] == config["model"]


def test_empty_values_are_reported():
    problems = data_source_problems({"lexicon": {"site": "s", "url": None, "licence": "l"}, "input_texts": {}})
    assert any("lexicon.url" in p for p in problems)
    assert any("input_texts.model" in p for p in problems)


def test_complete_record_has_no_problems():
    full = {
        "lexicon": {"site": "s", "url": "u", "licence": "l"},
        "input_texts": {"generator": "g", "model": "m", "licence": "l"},
    }
    assert data_source_problems(full) == []
