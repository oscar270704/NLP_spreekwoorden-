"""Fit judge and fit table (AGENTS.md rule 6). A fake judge, so no model is downloaded."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from spreekwoord.judge import FitTable, expected_score, judge_pairs, score_to_fit, table_key, table_path
from spreekwoord.reward import FitSettings, fit_score

REPO = Path(__file__).resolve().parents[1]
LEXICON = {
    "p1": {"proverb_id": "p1", "canonical_form": "blorp de kwarg/kwerg", "paraphrase": "hard werken"},
    "p2": {"proverb_id": "p2", "canonical_form": "zwiep na vrol", "paraphrase": "de zee is koud"},
}
CONFIG = {"fit_judge": {"model": "fake", "table": "test-table"}}


class FakeJudge:
    def __init__(self):
        self.calls = []

    def score(self, items):
        self.calls.extend(items)
        return [{"score": 5.0 if "werken" in meaning else 1.0, "probs": [0, 0, 0, 0, 1], "mass": 1.0}
                for _, _, meaning in items]


def test_expected_score_and_fit():
    assert expected_score([0, 0, 0, 0, 1]) == 5.0
    assert expected_score([1, 0, 0, 0, 1]) == 3.0
    assert expected_score([0.2, 0.2, 0.2, 0.2, 0.2]) == pytest.approx(3.0)  # unnormalised is fine
    with pytest.raises(ValueError):
        expected_score([0, 0, 0, 0, 0])
    assert [score_to_fit(s) for s in (1, 3, 5)] == [0.0, 0.5, 1.0]


def test_table_key_ignores_whitespace_differences():
    assert table_key("Een  tekst.\n", "p1") == table_key("Een tekst.", "p1")


def test_judge_pairs_writes_resumes_and_skips(isolated_paths):
    judge = FakeJudge()
    pairs = [("Hij werkt hard.", "p1"), ("Hij werkt hard.", "p2"), ("Hij werkt hard.", "p1"), ("x", "unknown")]
    path, counts = judge_pairs(pairs, LEXICON, CONFIG, judge=judge, progress=False)
    assert path == table_path(CONFIG) and counts["new"] == 2
    assert [c[1] for c in judge.calls] == ["blorp de kwarg", "zwiep na vrol"]  # one readable form
    # A cut-off last line is judged again; nothing else is.
    path.write_text(path.read_text(encoding="utf-8") + '{"key": "broken', encoding="utf-8")
    judge2 = FakeJudge()
    _, counts = judge_pairs(pairs + [("Nog een.", "p2")], LEXICON, CONFIG, judge=judge2, progress=False)
    assert counts["new"] == 1 and len(judge2.calls) == 1
    table = FitTable.load(path)
    assert len(table) == 3
    assert table.get("Hij werkt hard.", "p1") == 1.0 and table.get("Hij werkt hard.", "p2") == 0.0
    assert table.get("Onbekend.", "p1") is None


def test_reward_reads_the_table_and_counts_missing_pairs_as_zero():
    table = FitTable([{"key": table_key("Bron.", "p1"), "score": 4.0}])
    settings = FitSettings(low=0.25, high=0.75, method="table")
    assert fit_score("x", "Bron.", None, settings, table=table, proverb_id="p1") == 1.0
    assert fit_score("x", "Bron.", None, settings, table=table, proverb_id="p2") == 0.0
    with pytest.raises(ValueError, match="table"):
        fit_score("x", "Bron.", None, settings, proverb_id="p1")


def test_retrieval_reranks_with_the_table():
    from spreekwoord.retrieval import ProverbRetriever

    lexicon = [
        {"proverb_id": pid, "canonical_form": f, "variants": [], "paraphrase": m}
        for pid, f, m in [("p1", "aa bb", "familie feest"), ("p2", "cc dd", "familie feest chaos"), ("p3", "ee ff", "zee")]
    ]
    text = "Het familie feest was chaos."
    table = FitTable([{"key": table_key(text, "p1"), "score": 2.0}, {"key": table_key(text, "p2"), "score": 5.0}])
    settings = {"top_k": 2, "analyzer": "char_wb", "ngram_range": [3, 5], "fields": ["paraphrase"],
                "rerank": {"method": "table", "pool": 3, "min_fit": 0.5}}
    assert ProverbRetriever(lexicon, settings, fit_table=table).retrieve(text) == ["p2"]
    with pytest.raises(ValueError, match="table"):
        ProverbRetriever(lexicon, settings)


def test_patch_uses_the_table_and_pins_both_models(tmp_path, monkeypatch):
    import importlib.util

    patch = yaml.safe_load((REPO / "configs" / "train.v8.patch.yaml").read_text(encoding="utf-8"))
    assert patch["reward"]["fit"]["method"] == "table" and patch["retrieval"]["rerank"]["method"] == "table"
    assert patch["reward"]["faithfulness"]["method"] == "aligned"

    spec = importlib.util.spec_from_file_location("make_v8_config", REPO / "scripts" / "make_v8_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "fit_judge" in module.REPLACED

    class Info:
        def __init__(self, name):
            self.sha = f"sha-of-{name}"

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda self, name: Info(name))
    copy = tmp_path / "patch.yaml"
    import re

    # Start from unpinned revisions, whatever the repo's patch file holds by now.
    raw = re.sub(rb"(?m)^(\s+revision: )\S+", rb"\1null", (REPO / "configs" / "train.v8.patch.yaml").read_bytes())
    copy.write_bytes(raw)
    pinned = module.pin_revisions(copy)
    pinned_yaml = yaml.safe_load(copy.read_text(encoding="utf-8"))
    assert pinned_yaml["nli"]["revision"] == f"sha-of-{patch['nli']['model']}"
    assert pinned_yaml["fit_judge"]["revision"] == f"sha-of-{patch['fit_judge']['model']}"
    assert pinned_yaml["retrieval"]["embedder"]["revision"] == f"sha-of-{patch['retrieval']['embedder']['model']}"
    assert len(pinned) == 3
    assert (b"\r\n" in copy.read_bytes()) == (b"\r\n" in raw)  # line endings kept
    assert module.pin_revisions(copy) == []  # pinned revisions are never changed
