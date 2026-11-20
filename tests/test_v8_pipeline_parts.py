"""Retrieval rerank, candidate cap, train-data filters, meta texts, config patch and reward-check.

Nonsense lexicon and texts; nothing here is data or a result.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from spreekwoord.examples import select_candidates
from spreekwoord.retrieval import ProverbRetriever
from spreekwoord.semantic import CachedNLI, OverlapNLI
from spreekwoord.textgen import meta_reason

REPO = Path(__file__).resolve().parents[1]


def row(pid, form, paraphrase):
    return {
        "proverb_id": pid,
        "canonical_form": form,
        "variants": [],
        "paraphrase": paraphrase,
        "type": "test only",
        "bekendheid": None,
        "regio": None,
        "source": "test, not data",
        "licence": "not applicable",
    }


LEXICON = [
    row("p1", "blorp de kwarg", "familie feest gezellig samen"),  # same topic, says little
    row("p2", "zwiep na vrol", "familie feest chaos rommel lawaai"),  # fits a chaotic party
    row("p3", "knor zaf", "zee blauw koud"),
]
SETTINGS = {"top_k": 2, "analyzer": "char_wb", "ngram_range": [3, 5], "fields": ["paraphrase"]}
TEXT = "Het familie feest was een chaos vol rommel en lawaai."


def test_rerank_orders_by_fit_and_drops_low_fit():
    plain = ProverbRetriever(LEXICON, SETTINGS)
    reranked = ProverbRetriever(
        LEXICON, {**SETTINGS, "rerank": {"pool": 3, "min_fit": 0.5}}, nli=CachedNLI(OverlapNLI())
    )
    assert reranked.retrieve(TEXT)[0] == "p2"
    assert "p3" not in reranked.retrieve(TEXT)
    assert set(plain.retrieve(TEXT)) >= {"p2"}


def test_rerank_needs_an_nli_scorer():
    with pytest.raises(ValueError, match="NLI"):
        ProverbRetriever(LEXICON, {**SETTINGS, "rerank": {"pool": 3}})


def test_candidate_cap_spreads_proverbs(use_lexicon):
    use_lexicon(LEXICON)
    retriever = ProverbRetriever(LEXICON, {**SETTINGS, "top_k": 1})
    rows = [{"text_id": f"t{i}", "text": TEXT} for i in range(10)]
    uncapped = select_candidates(rows, retriever)
    capped = select_candidates(rows, retriever, max_share=0.2)
    assert len({tuple(c) for _, c in uncapped}) == 1
    first = uncapped[0][1][0]
    assert sum(first in c for _, c in capped) == 2  # ceil(0.2 * 10)


@pytest.mark.parametrize(
    "text",
    [
        "Ik ben een AI en kan geen persoonlijke ervaringen hebben of nieuwe hobby's beginnen.",
        "Ook ben ik een AI die kan helpen met zinnen, maar niet met berichten naar vrienden.",
        "Ze had nog nooit planten gehad. De eerste zin beschrijft de setting: een zonnige middag.",
    ],
)
def test_generator_commentary_is_meta(text):
    assert meta_reason(text) == "meta_text"


@pytest.mark.parametrize(
    "text",
    [
        "Op het familiefeest vroeg de verkoper: 'Kan ik je helpen?' Iedereen lachte.",
        "Mijn auto heeft het vandaag voor gezien. Gelukkig is er een garage in de buurt.",
    ],
)
def test_ordinary_text_is_not_meta(text):
    assert meta_reason(text) is None


def test_make_v8_config_merges_and_keeps_other_sections():
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_v8_config", REPO / "scripts" / "make_v8_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = {
        "run_name": "qwen-grpo",
        "retrieval": {"method": "embedding", "top_k": 3},
        "grpo": {"learning_rate": 5e-6, "max_completion_length": 256},
        "prompt": {"system": "s", "user": "u {candidates} {text}"},
        "reward": {"old": True},
    }
    patch = yaml.safe_load((REPO / "configs" / "train.v8.patch.yaml").read_text(encoding="utf-8"))
    merged = module.apply_patch(base, patch, with_prompt=False)
    assert merged["run_name"] == "qwen-grpo" + patch["run_name_suffix"]
    assert merged["retrieval"]["method"] == "embedding" and "rerank" in merged["retrieval"]
    assert merged["grpo"]["learning_rate"] == 5e-6 and merged["grpo"]["max_completion_length"] == 384
    assert merged["prompt"] == base["prompt"]
    assert merged["reward"] == patch["reward"]
    assert module.apply_patch(merged, patch, with_prompt=True)["run_name"] == "qwen-grpo" + patch["run_name_suffix"]
    prompted = module.apply_patch(base, patch, with_prompt=True)["prompt"]
    assert "{candidates}" in prompted["user"] and "{text}" in prompted["user"]


def test_read_human_scores_accepts_the_claude_sheet(tmp_path):
    from spreekwoord.diagnostics import read_human_scores

    path = tmp_path / "scores.csv"
    path.write_text("text_id;herschrijving;context;toepasselijkheid\ndev-1;2;5;1\ndev-2;4;5;5\n", encoding="utf-8")
    scores = read_human_scores(path)
    assert scores["dev-1"] == {"natuurlijkheid": 2.0, "betekenis": 5.0, "passendheid": 1.0, "totaal": 8.0}


def test_pairwise_agreement():
    from spreekwoord.diagnostics import pairwise_agreement

    assert pairwise_agreement([1, 2, 3], [1, 2, 3]) == 1.0
    assert pairwise_agreement([3, 2, 1], [1, 2, 3]) == 0.0
    assert pairwise_agreement([1, 1], [1, 2]) == 0.5


def test_reward_check_end_to_end(use_lexicon, tmp_path):
    from spreekwoord.diagnostics import reward_check

    use_lexicon(LEXICON)
    patch = yaml.safe_load((REPO / "configs" / "train.v8.patch.yaml").read_text(encoding="utf-8"))
    config = {
        "seed": 1,
        "reward": patch["reward"],
        "embedder": {"backend": "hashing"},
        "fit_judge": {"model": "fake", "table": "check-test"},
    }
    source = "Het familie feest was een chaos vol rommel en lawaai. Iedereen at taart."
    from spreekwoord.judge import FitTable, judge_pairs, table_path

    class FakeJudge:
        def score(self, items):
            return [{"score": 5.0, "probs": [], "mass": 1.0} for _ in items]

    judge_pairs([(source, "p2")], {e["proverb_id"]: e for e in LEXICON}, config, judge=FakeJudge(), progress=False)
    assert FitTable.load(table_path(config)).get(source, "p2") == 1.0
    rows, lines = [], ["text_id;totaal"]
    for i in range(12):
        good = i % 2 == 0
        completion = (
            "Het familie feest was een chaos vol rommel en lawaai, echt zwiep na vrol. Iedereen at taart."
            if good
            else "Iedereen at taart."
        )
        rows.append({"text_id": f"d{i}", "source_text": source, "candidate_ids": ["p2"], "source_proverb_ids": [], "completion": completion})
        lines.append(f"d{i};{12 if good else 3}")
    generations = tmp_path / "dev.jsonl"
    generations.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    ratings = tmp_path / "ratings.csv"
    ratings.write_text("\n".join(lines), encoding="utf-8")
    path, report = reward_check(generations, ratings, config, resamples=50)
    assert path.exists() and report["n"] == 12
    assert report["spearman_total"] > 0.8
    assert report["pairwise_agreement_total"] == 1.0


def test_add_proverb_names_to_an_old_scores_file(use_lexicon, tmp_path):
    import importlib.util

    use_lexicon(LEXICON)
    spec = importlib.util.spec_from_file_location("add_names", REPO / "scripts" / "add_proverb_names.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old = {"text_id": "d1", "candidate_ids": ["p2", "pX"], "detail": {"new_ids": ["p2"], "fit_by_id": {"p2": 0.7}},
           "matches": [{"proverb_id": "p2", "span": [0, 13], "matched_text": "zwiep na vrol"}]}
    source = tmp_path / "old.scores.jsonl"
    source.write_text(json.dumps(old) + "\n", encoding="utf-8")
    assert module.main([str(source)]) == 0
    row = json.loads((tmp_path / "old.scores.named.jsonl").read_text(encoding="utf-8"))
    assert row["candidates"][0]["form"] == "zwiep na vrol"
    assert row["candidates"][1] == {"proverb_id": "pX", "form": None, "paraphrase": None}
    assert row["proverbs_used"] == [
        {"proverb_id": "p2", "form": "zwiep na vrol", "paraphrase": LEXICON[1]["paraphrase"], "matched_text": "zwiep na vrol", "fit": 0.7}
    ]


def test_retrieval_adds_search_prefixes_and_can_use_its_own_embedder(use_lexicon):
    from spreekwoord.retrieval import build_retriever

    class Recorder:
        def __init__(self):
            self.seen = []

        def encode(self, texts):
            import numpy as np

            self.seen.extend(texts)
            return np.ones((len(texts), 2)) / np.sqrt(2)

    recorder = Recorder()
    settings = {"method": "embedding", "fields": ["paraphrase"], "top_k": 1,
                "query_prefix": "query: ", "passage_prefix": "passage: "}
    retriever = ProverbRetriever(LEXICON, settings, embedder=recorder)
    retriever.retrieve("Een tekst.")
    assert recorder.seen[0] == "passage: " + LEXICON[0]["paraphrase"]
    assert recorder.seen[-1] == "query: Een tekst."

    use_lexicon(LEXICON)
    config = {"embedder": {"backend": "hashing"}, "retrieval": {**settings, "embedder": {"backend": "hashing"}}}
    assert build_retriever(config).query_prefix == "query: "
    with pytest.raises(ValueError):
        build_retriever({**config, "retrieval": {**settings, "embedder": {"backend": "nope"}}})

