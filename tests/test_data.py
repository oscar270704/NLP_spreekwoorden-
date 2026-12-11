"""Reading splits and the lexicon through load_paths()."""
from __future__ import annotations

import json

import pytest
import yaml

from spreekwoord.data import read_lexicon, read_split
from spreekwoord.paths import ENV_OVERRIDE, REQUIRED_KEYS


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def split_row(text_id, split):
    return {"text_id": text_id, "text": "Zwom.", "persona_id": "x", "topic": "y", "split": split}


@pytest.fixture
def splits(tmp_path, monkeypatch):
    locations = {key: str(tmp_path / key) for key in REQUIRED_KEYS}
    for name in ("train", "dev", "test"):
        locations[f"split_{name}"] = str(tmp_path / f"{name}.jsonl")
    config = tmp_path / "paths.yaml"
    config.write_text(yaml.safe_dump(locations), encoding="utf-8")
    monkeypatch.setenv(ENV_OVERRIDE, str(config))
    return tmp_path


def test_reads_the_named_split(splits):
    write_jsonl(splits / "dev.jsonl", [split_row("d1", "dev"), split_row("d2", "dev")])
    assert [r["text_id"] for r in read_split("dev")] == ["d1", "d2"]


def test_reading_dev_never_opens_test(splits):
    write_jsonl(splits / "dev.jsonl", [split_row("d1", "dev")])
    (splits / "test.jsonl").write_text("not json at all", encoding="utf-8")
    assert len(read_split("dev")) == 1


def test_split_field_must_match_file(splits):
    write_jsonl(splits / "dev.jsonl", [split_row("d1", "train")])
    with pytest.raises(ValueError, match="split"):
        read_split("dev")


def test_duplicate_text_id_is_an_error(splits):
    write_jsonl(splits / "dev.jsonl", [split_row("d1", "dev"), split_row("d1", "dev")])
    with pytest.raises(ValueError, match="duplicate"):
        read_split("dev")


def test_unknown_split_name_is_an_error(splits):
    with pytest.raises(ValueError):
        read_split("validation")


def test_malformed_row_is_an_error(splits):
    write_jsonl(splits / "dev.jsonl", [{"text_id": "d1"}])
    with pytest.raises(ValueError):
        read_split("dev")


def lexicon_row(proverb_id):
    return {
        "proverb_id": proverb_id,
        "canonical_form": "a",
        "variants": [],
        "paraphrase": "b",
        "type": "c",
        "bekendheid": None,
        "regio": None,
        "source": "d",
        "licence": "e",
    }


def test_read_lexicon(use_lexicon):
    use_lexicon([lexicon_row("p1"), lexicon_row("p2")])
    assert [e["proverb_id"] for e in read_lexicon()] == ["p1", "p2"]


def test_lexicon_duplicate_id_is_an_error(use_lexicon):
    use_lexicon([lexicon_row("p1"), lexicon_row("p1")])
    with pytest.raises(ValueError, match="duplicate"):
        read_lexicon()


def test_missing_lexicon_is_an_error():
    with pytest.raises(FileNotFoundError):
        read_lexicon()
