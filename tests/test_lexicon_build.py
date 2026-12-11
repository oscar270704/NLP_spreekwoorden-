"""The draft lexicon: which files and meanings are used are settings, and it never reaches data/gold."""
from __future__ import annotations

import json

import pytest
import yaml

from spreekwoord.lexicon_build import DEFAULT_LEXICON_CONFIG, build_lexicon
from spreekwoord.schema import validate_lexicon_entry


def entry(proverb_id, paraphrase, kind="spreekwoord"):
    return {"proverb_id": proverb_id, "canonical_form": f"vorm {proverb_id}", "paraphrase": paraphrase, "type": kind, "source": "site"}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def run(tmp_path):
    write(tmp_path / "main.jsonl", [entry("a", "A"), entry("b", "B"), entry("c", "met de hand"), entry("e", "")])
    write(tmp_path / "unsure.jsonl", [entry("d", "D", kind=None)])
    write(
        tmp_path / "sug.jsonl",
        [
            {"proverb_id": "a", "paraphrase_suggestion": "A", "zekerheid": "zeker"},
            {"proverb_id": "b", "paraphrase_suggestion": "B", "zekerheid": "onzeker"},
            {"proverb_id": "c", "paraphrase_suggestion": "voorstel", "zekerheid": "gok"},
            {"proverb_id": "d", "paraphrase_suggestion": "D", "zekerheid": "gok"},
        ],
    )

    def _run(meanings, unsure=False, output="draft.jsonl", main=True):
        config = {
            "files": {str(tmp_path / "main.jsonl"): main, str(tmp_path / "unsure.jsonl"): unsure},
            "meanings": meanings,
            "suggestions": str(tmp_path / "sug.jsonl"),
            "output": str(tmp_path / output),
            "default_type": "onbekend",
            "licence": "x",
            "suggestion_note": "niet nagekeken",
        }
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        report = build_lexicon(path)
        rows = [json.loads(line) for line in (tmp_path / output).read_text(encoding="utf-8").splitlines()]
        return report, {r["proverb_id"]: r for r in rows}

    return _run


def test_zeker_meanings_and_hand_edits(run):
    report, rows = run(["zeker"])
    assert set(rows) == {"a", "c"}
    assert report["left_out_onzeker"] == 1 and report["left_out_no_meaning"] == 1 and report["by_hand"] == 1


def test_meaning_levels_are_a_setting(run):
    assert set(run(["zeker", "onzeker"])[1]) == {"a", "b", "c"}


def test_files_are_a_setting(run):
    assert set(run(["zeker", "gok"], unsure=True)[1]) == {"a", "c", "d"}
    assert set(run(["gok"], unsure=True, main=False)[1]) == {"d"}


def test_rows_are_valid_and_marked_unreviewed(run):
    rows = run(["zeker"], unsure=True)[1]
    for row in rows.values():
        validate_lexicon_entry(row)
    assert "niet nagekeken" in rows["a"]["source"]
    assert "niet nagekeken" not in rows["c"]["source"]


def test_empty_type_gets_the_default(run):
    assert run(["gok"], unsure=True)[1]["d"]["type"] == "onbekend"


def test_unknown_level_is_refused(run):
    with pytest.raises(ValueError, match="meanings"):
        run(["misschien"])


def test_no_file_is_refused(run):
    with pytest.raises(ValueError, match="files"):
        run(["zeker"], main=False)


def test_never_writes_to_gold(run):
    with pytest.raises(ValueError, match="gold"):
        run(["zeker"], output="gold/x.jsonl")


def test_repo_settings():
    config = yaml.safe_load(DEFAULT_LEXICON_CONFIG.read_text(encoding="utf-8"))
    assert config["meanings"] == ["zeker"]
    assert config["files"]["data/interim/spreekwoorden.jsonl"] is True


def test_reviewed_entries_are_kept_whatever_the_level(tmp_path):
    checked = dict(entry("r", "B"), nagekeken=True)
    write(tmp_path / "main.jsonl", [entry("b", "B"), checked])
    write(
        tmp_path / "sug.jsonl",
        [
            {"proverb_id": "b", "paraphrase_suggestion": "B", "zekerheid": "gok"},
            {"proverb_id": "r", "paraphrase_suggestion": "B", "zekerheid": "gok"},
        ],
    )
    config = {
        "files": {str(tmp_path / "main.jsonl"): True},
        "meanings": ["zeker"],
        "suggestions": str(tmp_path / "sug.jsonl"),
        "output": str(tmp_path / "draft.jsonl"),
        "default_type": "onbekend",
        "licence": "l",
        "suggestion_note": "voorstel",
        "reviewed_note": "nagekeken",
    }
    (tmp_path / "lexicon.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    summary = build_lexicon(tmp_path / "lexicon.yaml")
    rows = [json.loads(line) for line in (tmp_path / "draft.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["proverb_id"] for r in rows] == ["r"]
    assert summary["reviewed"] == 1 and summary["left_out_gok"] == 1
    assert rows[0]["source"].endswith("; nagekeken")
