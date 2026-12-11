"""Real runs must refuse the stub matcher, test data, unpinned models and untraceable code."""
from __future__ import annotations

import pytest

from spreekwoord import guards, matching, provenance, runmeta

CONFIG = {
    "model": {"revision": "abc"},
    "embedder": {"backend": "transformer", "revision": "def"},
}


@pytest.fixture
def clean(monkeypatch):
    def real_matcher(text):
        return []

    real_matcher.__module__ = "person_a.matcher"
    monkeypatch.setattr(provenance, "data_source_problems", lambda sources: [])
    monkeypatch.setattr(matching, "find_proverbs", real_matcher)
    monkeypatch.setattr(runmeta, "git_state", lambda: {"commit": "c", "dirty": False, "error": None})


def test_clean_setup_passes(clean):
    assert guards.real_run_problems(CONFIG) == []


def test_stub_matcher_is_refused(monkeypatch):
    from spreekwoord import matching_stub

    monkeypatch.setattr(matching, "find_proverbs", matching_stub.find_proverbs)
    monkeypatch.setattr(runmeta, "git_state", lambda: {"commit": "c", "dirty": False, "error": None})
    assert any("stub" in p for p in guards.real_run_problems(CONFIG))


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"model": {"revision": None}}, "model.revision"),
        ({"embedder": {"backend": "transformer", "revision": None}}, "embedder.revision"),
        ({"embedder": {"backend": "hashing"}}, "hashing"),
        ({"retrieval": {"embedder": {"backend": "transformer", "revision": None}}}, "retrieval.embedder.revision"),
        ({"fit_judge": {"model": "judge", "revision": None}}, "fit_judge.revision"),
        ({"nli": {"backend": "transformer", "revision": None}}, "nli.revision"),
    ],
)
def test_unsuitable_config_is_refused(clean, change, expected):
    assert any(expected in p for p in guards.real_run_problems({**CONFIG, **change}))


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"commit": None, "dirty": None, "error": "no repo"}, "no git commit"),
        ({"commit": "c", "dirty": True, "error": None}, "uncommitted"),
    ],
)
def test_untraceable_code_is_refused(clean, monkeypatch, state, expected):
    monkeypatch.setattr(runmeta, "git_state", lambda: state)
    assert any(expected in p for p in guards.real_run_problems(CONFIG))


def test_require_real_run_lists_the_problems(monkeypatch):
    monkeypatch.setattr(guards, "real_run_problems", lambda config: ["one", "two"])
    with pytest.raises(SystemExit, match="one"):
        guards.require_real_run({})


def test_last_complete_checkpoint_skips_a_folder_cut_off_by_a_disconnect(tmp_path):
    from spreekwoord.training import last_complete_checkpoint

    assert last_complete_checkpoint(tmp_path / "absent") is None
    for step, complete in ((5, True), (10, True), (15, False)):
        folder = tmp_path / f"checkpoint-{step}"
        folder.mkdir()
        if complete:
            (folder / "trainer_state.json").write_text("{}", encoding="utf-8")
    assert last_complete_checkpoint(tmp_path).endswith("checkpoint-10")


def test_empty_data_sources_are_refused(monkeypatch):
    monkeypatch.setattr(provenance, "load_data_sources", lambda: {"lexicon": {}, "input_texts": {}})
    assert any("data_sources.yaml" in p for p in guards.real_run_problems(CONFIG))


def test_draft_lexicon_gets_a_warning(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "load_paths", lambda: {"lexicon": tmp_path / "lexicon_draft.jsonl"})
    assert "unreviewed" in guards.draft_lexicon_warning()
    monkeypatch.setattr(guards, "load_paths", lambda: {"lexicon": tmp_path / "lexicon.jsonl"})
    assert guards.draft_lexicon_warning() is None
