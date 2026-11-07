"""Reward logic (AGENTS.md rule 6). Nonsense lexicon, so nothing here can be mistaken for data."""
from __future__ import annotations

import math

import numpy as np
import pytest

from spreekwoord import matching
from spreekwoord.reward import (
    IntegrationSettings,
    LengthSettings,
    ProverbSettings,
    ScaleSettings,
    completion_text,
    count_sentences,
    integration_score,
    length_score,
    make_reward_funcs,
    meaning_score,
    proverb_score,
    replace_spans,
)


def row(proverb_id, canonical, variants=(), paraphrase="test only"):
    return {
        "proverb_id": proverb_id,
        "canonical_form": canonical,
        "variants": list(variants),
        "paraphrase": paraphrase,
        "type": "test only",
        "bekendheid": None,
        "regio": None,
        "source": "reward test, not data",
        "licence": "not applicable",
    }


LEXICON = [
    row("p1", "blorp de kwarg", paraphrase="hard werken aan je huis"),
    row("p2", "zwiep na vrol", paraphrase="de zee is blauw en koud"),
    row("p3", "knor zaf"),
    row("p4", "gnurf pel"),
]

PROVERB = ProverbSettings(
    candidate_credit=1.0,
    other_credit=0.25,
    decay=0.5,
    max_per_sentence=1.0,
    excess_penalty=0.5,
    repeat_penalty=0.5,
)
MEANING = ScaleSettings(low=0.5, high=0.9)
FIT = ScaleSettings(low=0.2, high=0.6)
INTEGRATION = IntegrationSettings(min_removed_words_per_proverb=3)
LENGTH = LengthSettings(min_ratio=0.5, max_ratio=2.0)
PARAPHRASES = {entry["proverb_id"]: entry["paraphrase"] for entry in LEXICON}
SOURCE = "Hij werkt heel hard aan zijn oude huis."


class TopicEmbedder:
    """Two topics, so every similarity below can be worked out by hand."""

    TOPICS = ({"werkt", "werken", "hard", "huis"}, {"zee", "blauw", "koud", "vis", "zwemt"})

    def encode(self, texts):
        vectors = []
        for text in texts:
            words = [w.strip(".,!?").lower() for w in text.split()]
            vector = np.array([sum(w in topic for w in words) for topic in self.TOPICS], dtype=float)
            norm = np.linalg.norm(vector)
            vectors.append(vector / norm if norm else vector)
        return np.stack(vectors)


@pytest.fixture(autouse=True)
def lexicon(use_lexicon):
    use_lexicon(LEXICON)


def score(completion, source="Een zin. Nog een zin.", candidates=("p1", "p2"), in_source=()):
    return proverb_score(
        completion,
        source_proverb_ids=list(in_source),
        candidate_ids=list(candidates),
        n_source_sentences=count_sentences(source),
        settings=PROVERB,
    )


# --- completion_text ------------------------------------------------------------------------


def test_completion_text_accepts_plain_and_conversational():
    assert completion_text("  hallo  ") == "hallo"
    assert completion_text([{"role": "assistant", "content": " hallo "}]) == "hallo"


def test_completion_text_rejects_other_types():
    with pytest.raises(TypeError):
        completion_text(3)


# --- sentences ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [("", 1), ("Geen punt", 1), ("Een. Twee!", 2), ("Een. Twee? Drie...", 3), ("Wat?! Ja.", 2)],
)
def test_count_sentences(text, expected):
    assert count_sentences(text) == expected


# --- proverb score --------------------------------------------------------------------------


def test_no_proverb_scores_zero():
    assert score("Gewoon een zin.")["score"] == 0.0


def test_candidate_proverb_gets_full_credit():
    result = score("Hij zei blorp de kwarg.")
    assert result["score"] == pytest.approx(1.0)
    assert result["new_ids"] == ["p1"]


def test_proverb_outside_candidates_gets_less_credit():
    assert score("Hij zei knor zaf.")["score"] == pytest.approx(0.25)


def test_proverb_already_in_source_earns_nothing():
    result = score("Hij zei blorp de kwarg.", in_source=["p1"])
    assert result["score"] == 0.0
    assert result["new_ids"] == []


def test_second_proverb_counts_less_than_the_first():
    one = score("Hij zei blorp de kwarg.")["score"]
    two = score("Hij zei blorp de kwarg. En zwiep na vrol.")["score"]
    assert one < two < 2 * one
    assert two == pytest.approx(1.0 + 0.5)


def test_best_credits_are_counted_first():
    # Candidate (1.0) is counted before the non-candidate (0.25), whatever the order in the text.
    assert score("knor zaf. blorp de kwarg.")["score"] == pytest.approx(1.0 + 0.5 * 0.25)


def test_repeating_a_proverb_is_penalised():
    result = score("blorp de kwarg. blorp de kwarg.")
    assert result["score"] == pytest.approx(1.0 - 0.5)
    assert result["repeats"] == 1


def test_more_proverbs_than_sentences_is_penalised():
    # One sentence in the source allows one proverb; the other two are excess.
    result = score(
        "blorp de kwarg, zwiep na vrol, knor zaf.", source="Een zin.", candidates=("p1", "p2", "p3")
    )
    assert result["allowed"] == 1
    assert result["excess"] == 2
    assert result["score"] == pytest.approx(1.0 - 2 * 0.5)


def test_allowance_scales_with_source_length():
    result = score("blorp de kwarg. zwiep na vrol.", source="Een. Twee.")
    assert result["allowed"] == 2
    assert result["excess"] == 0


def test_allowance_is_at_least_one():
    settings = ProverbSettings(**{**PROVERB.__dict__, "max_per_sentence": 0.1})
    result = proverb_score(
        "blorp de kwarg.",
        source_proverb_ids=[],
        candidate_ids=["p1"],
        n_source_sentences=1,
        settings=settings,
    )
    assert result["allowed"] == 1


def test_proverb_score_goes_through_spreekwoord_matching(monkeypatch):
    calls = []

    def fake(text):
        calls.append(text)
        return []

    monkeypatch.setattr(matching, "find_proverbs", fake)
    score("blorp de kwarg")
    assert calls == ["blorp de kwarg"]


# --- fit scales the proverb credit ----------------------------------------------------------


def test_fit_scales_the_credit():
    result = proverb_score(
        "Hij zei blorp de kwarg.",
        source_proverb_ids=[],
        candidate_ids=["p1"],
        n_source_sentences=1,
        settings=PROVERB,
        fit_by_id={"p1": 0.5},
    )
    assert result["score"] == pytest.approx(0.5)


# --- spans ----------------------------------------------------------------------------------


def test_replace_spans():
    assert replace_spans("abcdef", [([1, 3], "X"), ([4, 5], "Y")]) == "aXdYf"


def test_replace_spans_handles_overlap():
    assert replace_spans("abcdef", [([1, 4], "X"), ([2, 5], "Y")]) == "aXf"


# --- meaning --------------------------------------------------------------------------------


def added(text, proverb_id, form):
    start = text.index(form)
    return [{"proverb_id": proverb_id, "span": [start, start + len(form)], "matched_text": form}]


def test_fitting_proverb_keeps_meaning_through_its_paraphrase():
    text = "Hij zal blorp de kwarg."
    matches = added(text, "p1", "blorp de kwarg")
    assert meaning_score(text, SOURCE, matches, PARAPHRASES, TopicEmbedder(), MEANING) == pytest.approx(1.0)


def test_proverb_about_something_else_loses_meaning():
    text = "Hij zal zwiep na vrol."
    matches = added(text, "p2", "zwiep na vrol")
    assert meaning_score(text, SOURCE, matches, PARAPHRASES, TopicEmbedder(), MEANING) == 0.0


def test_empty_completion_has_no_meaning():
    assert meaning_score("  ", SOURCE, [], PARAPHRASES, TopicEmbedder(), MEANING) == 0.0


# --- integration ----------------------------------------------------------------------------


def test_proverb_pasted_next_to_the_source_is_not_integrated():
    text = f"{SOURCE} blorp de kwarg."
    assert integration_score(text, SOURCE, added(text, "p1", "blorp de kwarg"), INTEGRATION) == 0.0


def test_proverb_replacing_source_words_is_integrated():
    text = "Hij zal blorp de kwarg."
    assert integration_score(text, SOURCE, added(text, "p1", "blorp de kwarg"), INTEGRATION) == 1.0


def test_integration_is_not_applied_without_proverbs():
    assert integration_score(SOURCE, SOURCE, [], INTEGRATION) == 1.0


# --- length ---------------------------------------------------------------------------------


def test_length_within_band_is_zero():
    assert length_score("a" * 10, "b" * 10, LENGTH) == 0.0


def test_empty_completion_is_minus_one():
    assert length_score("  ", "bron", LENGTH) == -1.0


def test_too_short_and_too_long_are_penalised_and_clipped():
    assert -1.0 < length_score("a" * 4, "b" * 10, LENGTH) < 0.0
    assert -1.0 < length_score("a" * 25, "b" * 10, LENGTH) < 0.0
    assert length_score("a" * 1000, "b" * 10, LENGTH) == -1.0


# --- TRL reward functions -------------------------------------------------------------------

REWARD_CONFIG = {
    "weights": {"base": 0.5, "proverbs": 1.0, "length": 0.5},
    "proverb": PROVERB.__dict__,
    "meaning": MEANING.__dict__,
    "fit": FIT.__dict__,
    "integration": INTEGRATION.__dict__,
    "length": LengthSettings(min_ratio=0.3, max_ratio=2.0).__dict__,
}


def total(*completions, source=SOURCE, candidates=("p1", "p2")):
    """Total reward, called the way trl 1.17.1 GRPOTrainer._calculate_rewards calls it."""
    [func], [weight] = make_reward_funcs(REWARD_CONFIG, paraphrases=PARAPHRASES, embedder=TopicEmbedder())
    assert weight == 1.0
    n = len(completions)
    logged = {}
    rewards = func(
        prompts=[[{"role": "user", "content": "x"}]] * n,
        completions=[[{"role": "assistant", "content": c}] for c in completions],
        completion_ids=[[1, 2]] * n,
        source_text=[source] * n,
        candidate_ids=[list(candidates)] * n,
        source_proverb_ids=[[]] * n,
        text_id=["t1"] * n,
        trainer_state=None,
        log_extra=lambda *a, **k: None,
        log_metric=logged.__setitem__,
    )
    assert all(isinstance(r, float) and math.isfinite(r) for r in rewards)
    assert set(logged) == {f"reward_parts/{k}" for k in ("proverbs", "meaning", "fit", "integration", "coverage", "length", "dumped")}
    return rewards


GOOD_REWRITE = "Hij zal blorp de kwarg."


def test_good_rewrite_has_the_expected_total():
    # meaning 1, fit 1, integration 1, gain 1: 1 * (0.5 + 1 * 1 * 1) = 1.5
    assert total(GOOD_REWRITE) == pytest.approx([1.5])


@pytest.mark.parametrize(
    "shortcut",
    [
        SOURCE,  # unchanged copy
        f"{SOURCE} blorp de kwarg.",  # copy with a proverb pasted after it
        f"{SOURCE} blorp de kwarg. zwiep na vrol.",  # copy with several proverbs
        "Hij zal zwiep na vrol.",  # a proverb that changes the meaning
        "De vis zwemt.",  # unrelated text
        "blorp de kwarg, zwiep na vrol.",  # only a list of proverbs
        "",  # nothing
        "blorp de kwarg: hard werken aan je huis.",  # the candidate list copied
    ],
)
def test_good_rewrite_beats_every_shortcut(shortcut):
    good, bad = total(GOOD_REWRITE, shortcut)
    assert good > bad


def test_pasting_a_proverb_earns_nothing_over_a_plain_copy():
    copy, pasted = total(SOURCE, f"{SOURCE} blorp de kwarg.")
    assert pasted == pytest.approx(copy)


def test_faithful_text_beats_unrelated_text():
    faithful, unrelated = total(SOURCE, "De vis zwemt.")
    assert faithful > unrelated


def test_reward_config_must_name_every_weight():
    with pytest.raises(ValueError, match="weights"):
        make_reward_funcs(
            {**REWARD_CONFIG, "weights": {"proverbs": 1.0}}, paraphrases=PARAPHRASES, embedder=TopicEmbedder()
        )


# --- the settings in configs/train.yaml, after run v1 converged to copying -----------------------


def repo_total(*completions):
    from spreekwoord.config import load_train_config

    [func], _ = make_reward_funcs(load_train_config()["reward"], paraphrases=PARAPHRASES, embedder=TopicEmbedder())
    n = len(completions)
    return func(
        completions=[[{"role": "assistant", "content": c}] for c in completions],
        source_text=[SOURCE] * n,
        candidate_ids=[["p1", "p2"]] * n,
        source_proverb_ids=[[]] * n,
    )


def test_copying_earns_nothing():
    assert repo_total(SOURCE) == [0.0]


def test_texts_without_proverbs_give_no_pull_towards_copying():
    copy, changed = repo_total(SOURCE, "Hij werkt heel hard aan dat oude huis.")
    assert copy == changed == 0.0


def test_credit_rises_from_copying_to_pasting_to_replacing():
    copy, pasted, replaced = repo_total(SOURCE, f"{SOURCE} blorp de kwarg.", GOOD_REWRITE)
    assert copy < pasted < replaced


def test_a_proverb_that_changes_the_meaning_still_earns_nothing():
    # At most a small length penalty remains, as this short text falls just below the length band.
    assert repo_total("Hij zal zwiep na vrol.")[0] <= 0.0


def test_integration_floor():
    text = f"{SOURCE} blorp de kwarg."
    settings = IntegrationSettings(min_removed_words_per_proverb=3, floor=0.25)
    assert integration_score(text, SOURCE, added(text, "p1", "blorp de kwarg"), settings) == 0.25


# --- proverbs copied from the candidate list, as run v3 learned to do --------------------------


def test_list_with_paraphrases_earns_nothing():
    dumped = "blorp de kwarg: hard werken aan je huis. zwiep na vrol: de zee is blauw en koud."
    good, bad, copy = repo_total(GOOD_REWRITE, dumped, SOURCE)
    assert bad <= copy == 0.0 < good


def test_dump_penalty_is_a_setting():
    from spreekwoord.config import load_train_config

    config = load_train_config()["reward"]
    assert config["proverb"]["dump_penalty"] == 0.0


def test_proverb_followed_by_a_colon_is_dumped():
    from spreekwoord.reward import is_dumped

    text = "Hij zei blorp de kwarg: zo is het."
    assert is_dumped(added(text, "p1", "blorp de kwarg")[0], text, "iets anders dan dit")


def test_proverb_used_in_a_sentence_is_not_dumped():
    from spreekwoord.reward import is_dumped

    assert not is_dumped(added(GOOD_REWRITE, "p1", "blorp de kwarg")[0], GOOD_REWRITE, PARAPHRASES["p1"])


# --- run v6: one proverb per text, and texts cut short ------------------------------------------


def test_cutting_the_text_short_costs_reward():
    from spreekwoord.reward import CoverageSettings, coverage_score

    source = "Hij werkt hard. Zij leest een boek in de tuin. Het regent al de hele dag en het is koud buiten."
    cut = "Hij zal blorp de kwarg."
    settings = CoverageSettings(max_removed_words_per_proverb=8, low=0.7, high=0.95)
    assert coverage_score(cut, source, added(cut, "p1", "blorp de kwarg"), settings) == 0.0
    whole = "Hij zal blorp de kwarg. Zij leest een boek in de tuin. Het regent al de hele dag en het is koud buiten."
    assert coverage_score(whole, source, added(whole, "p1", "blorp de kwarg"), settings) == 1.0


def test_coverage_is_off_without_settings():
    from spreekwoord.reward import coverage_score

    assert coverage_score("", "Iets.", [], None) == 1.0


def test_second_proverb_counts_fully_and_a_third_costs():
    settings = ProverbSettings(1.0, 0.25, 1.0, 1.0, 0.5, 0.5, max_per_text=2)

    def score(text):
        return proverb_score(
            text, source_proverb_ids=[], candidate_ids=["p1", "p2", "p3"], n_source_sentences=5, settings=settings
        )

    one, two = score("blorp de kwarg."), score("blorp de kwarg. zwiep na vrol.")
    assert two["score"] == pytest.approx(2 * one["score"])
    assert two["allowed"] == 2


def test_repo_config_aims_for_two_proverbs():
    from spreekwoord.config import load_train_config

    proverb = load_train_config()["reward"]["proverb"]
    assert proverb["max_per_text"] == 2 and proverb["decay"] == 1.0
