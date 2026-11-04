"""Tests never touch real data: every test gets a paths config in its own temp directory."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from spreekwoord.paths import ENV_OVERRIDE, REQUIRED_KEYS


def write_paths_config(tmp_path: Path, lexicon: Path) -> Path:
    locations = {key: str(tmp_path / key) for key in REQUIRED_KEYS}
    locations["lexicon"] = str(lexicon)
    config = tmp_path / "paths.yaml"
    config.write_text(yaml.safe_dump(locations), encoding="utf-8")
    return config


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    config = write_paths_config(tmp_path, tmp_path / "absent_lexicon.jsonl")
    monkeypatch.setenv(ENV_OVERRIDE, str(config))
    return config


@pytest.fixture
def use_lexicon(tmp_path, monkeypatch):
    """Point the paths config at a lexicon made of the given rows."""

    def _use(rows: list[dict]) -> Path:
        lexicon = tmp_path / "lexicon.jsonl"
        lexicon.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
        monkeypatch.setenv(ENV_OVERRIDE, str(write_paths_config(tmp_path, lexicon)))
        return lexicon

    return _use
