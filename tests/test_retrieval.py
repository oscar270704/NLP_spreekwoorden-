"""Candidate retrieval. Nonsense lexicon, so nothing here can be mistaken for data."""
from __future__ import annotations

import pytest

from spreekwoord.retrieval import ProverbRetriever

SETTINGS = {"top_k": 2, "analyzer": "char_wb", "ngram_range": [3, 5], "fields": ["paraphrase"]}


def entry(proverb_id, paraphrase, canonical="vorm"):
    return {
        "proverb_id": proverb_id,
        "canonical_form": f"{canonical} {proverb_id}",
        "variants": [],
        "paraphrase": paraphrase,
        "type": "test only",
        "bekendheid": None,
        "regio": None,
        "source": "retrieval test, not data",
        "licence": "not applicable",
    }


LEXICON = [
    entry("p1", "grompel de vlurk met zorg"),
    entry("p2", "snabbel over de knorrige trap"),
    entry("p3", "wiebel wiebel zonder einde"),
]


def test_most_similar_paraphrase_ranks_first():
    retriever = ProverbRetriever(LEXICON, SETTINGS)
    assert retriever.retrieve("Zij grompelde de vlurk met veel zorg.")[0] == "p1"
    assert retriever.retrieve("De knorrige trap, daar snabbelt hij over.")[0] == "p2"


def test_returns_top_k_distinct_ids():
    ids = ProverbRetriever(LEXICON, SETTINGS).retrieve("wiebel")
    assert len(ids) == 2 and len(set(ids)) == 2


def test_top_k_larger_than_lexicon_returns_all():
    ids = ProverbRetriever(LEXICON, {**SETTINGS, "top_k": 10}).retrieve("wiebel")
    assert sorted(ids) == ["p1", "p2", "p3"]


def test_is_deterministic_and_breaks_ties_by_lexicon_order():
    retriever = ProverbRetriever(LEXICON, SETTINGS)
    # Nothing in common with any paraphrase: every score is 0, so lexicon order decides.
    assert retriever.retrieve("qqqq") == ["p1", "p2"]
    assert retriever.retrieve("qqqq") == retriever.retrieve("qqqq")


def test_canonical_form_can_be_searched():
    lexicon = [entry("p1", "aaa", canonical="trompeloef"), entry("p2", "bbb", canonical="zuzel")]
    settings = {**SETTINGS, "top_k": 1, "fields": ["paraphrase", "canonical_form"]}
    assert ProverbRetriever(lexicon, settings).retrieve("trompeloef") == ["p1"]


def test_lexicon_is_mapped_by_id():
    retriever = ProverbRetriever(LEXICON, SETTINGS)
    assert retriever.entry("p2")["paraphrase"] == "snabbel over de knorrige trap"


def test_empty_lexicon_is_an_error():
    with pytest.raises(ValueError):
        ProverbRetriever([], SETTINGS)


def test_unknown_field_is_an_error():
    with pytest.raises(ValueError):
        ProverbRetriever(LEXICON, {**SETTINGS, "fields": ["nonsense"]})


def test_excluded_proverbs_are_not_proposed():
    retriever = ProverbRetriever(LEXICON, SETTINGS)
    assert "p1" not in retriever.retrieve("Zij grompelde de vlurk met veel zorg.", exclude=["p1"])


def test_min_score_drops_unrelated_proverbs():
    assert ProverbRetriever(LEXICON, {**SETTINGS, "min_score": 0.01}).retrieve("qqqq") == []


def test_embedding_method_needs_an_embedder():
    with pytest.raises(ValueError, match="embedder"):
        ProverbRetriever(LEXICON, {**SETTINGS, "method": "embedding"})


def test_embedding_method_ranks_with_the_embedder():
    from spreekwoord.semantic import build_embedder

    retriever = ProverbRetriever(
        LEXICON, {**SETTINGS, "method": "embedding"}, embedder=build_embedder({"backend": "hashing"})
    )
    assert retriever.retrieve("grompel de vlurk met zorg")[0] == "p1"
