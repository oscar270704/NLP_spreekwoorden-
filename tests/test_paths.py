from __future__ import annotations

from pathlib import Path

import pytest

from spreekwoord.paths import DEFAULT_CONFIG, REPO_ROOT, REQUIRED_KEYS, load_paths


def test_repo_config_has_every_key():
    paths = load_paths(DEFAULT_CONFIG)
    assert paths.keys() == REQUIRED_KEYS
    assert paths["lexicon"] == REPO_ROOT / "data/interim/lexicon_draft.jsonl"


def test_repo_config_never_points_at_fixtures():
    fixtures = REPO_ROOT / "tests" / "fixtures"
    assert not any(path.is_relative_to(fixtures) for path in load_paths(DEFAULT_CONFIG).values())


def test_splits_are_separate_files():
    paths = load_paths(DEFAULT_CONFIG)
    assert len({paths["split_train"], paths["split_dev"], paths["split_test"]}) == 3


def test_missing_key_is_an_error(tmp_path: Path):
    config = tmp_path / "paths.yaml"
    config.write_text("lexicon: x.jsonl\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        load_paths(config)
