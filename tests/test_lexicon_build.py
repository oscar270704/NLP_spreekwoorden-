"""The draft lexicon: which meanings are used must be a setting, and never reach data/gold."""
from __future__ import annotations

import json

import pytest
import yaml

from spreekwoord.lexicon_build import DEFAULT_LEXICON_CONFIG, build_lexicon
from spreekwoord.schema import validate_lexicon_entry


def form(proverb_id, paraphrase=None):
    return {"proverb_id": proverb_id, "canonical_form": f"vorm {proverb_id}", "paraphrase": paraphrase, "type": None, "source": "site"}


def suggestion(proverb_id, level, text):
    return {"proverb_id": proverb_id, "paraphrase_suggestion": text, "zekerheid": level}


@pytest.fixture
def run(tmp_path):
    (tmp_path / "forms.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in [form("a"), form("b"), form("c"), form("d", "met de hand")]),
        encoding="utf-8",
    )
    (tmp_path / "sug.jsonl").write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in [suggestion("a", "zeker", "A"), suggestion("b", "onzeker", "B"), suggestion("c", "onbekend", None), suggestion("d", "zeker", "fout")]
        ),
        encoding="utf-8",
    )

    def _run(levels, output="draft.jsonl"):
        config = {
            "proverbs": str(tmp_path / "forms.jsonl"),
            "suggestions": str(tmp_path / "sug.jsonl"),
            "output": str(tmp_path / output),
            "use_suggestions": levels,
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


def test_only_zeker_by_default_setting(run):
    report, rows = run(["zeker"])
    assert set(rows) == {"a", "d"}
    assert report["suggestion_zeker"] == 1 and report["by_hand"] == 1 and report["left_out"] == 2


def test_the_setting_changes_the_selection(run):
    assert set(run(["zeker", "onzeker"])[1]) == {"a", "b", "d"}
    assert set(run([])[1]) == {"d"}


def test_meaning_by_hand_always_wins(run):
    assert run(["zeker"])[1]["d"]["paraphrase"] == "met de hand"


def test_rows_are_valid_and_marked_unreviewed(run):
    rows = run(["zeker"])[1]
    for entry in rows.values():
        validate_lexicon_entry(entry)
    assert "niet nagekeken" in rows["a"]["source"]
    assert "niet nagekeken" not in rows["d"]["source"]
    assert rows["a"]["type"] == "onbekend"


def test_unknown_setting_is_refused(run):
    with pytest.raises(ValueError, match="use_suggestions"):
        run(["misschien"])


def test_never_writes_to_gold(run):
    with pytest.raises(ValueError, match="gold"):
        run(["zeker"], output="gold/x.jsonl")


def test_repo_setting_is_the_agreed_default():
    assert yaml.safe_load(DEFAULT_LEXICON_CONFIG.read_text(encoding="utf-8"))["use_suggestions"] == ["zeker"]
