"""Reward v8 (AGENTS.md rule 6): NLI fit, faithfulness, overlaps, placement, dumps and form.

Nonsense proverbs and a stand-in NLI (word overlap), so every number can be worked out by hand and
nothing here can be mistaken for data or results.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from spreekwoord.lexicon_filter import display_form, ignored_ids
from spreekwoord.reward import (
    COMPONENTS,
    FormSettings,
    IntegrationSettings,
    RewardSettings,
    form_flags,
    integration_score,
    is_dumped,
    listed_proverbs,
    make_reward_funcs,
    resolve_overlaps,
    score_completion,
)
from spreekwoord.judge import FitTable, table_key
from spreekwoord.semantic import CachedNLI, OverlapNLI

PATCH = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "train.v8.patch.yaml").read_text("utf-8"))
REWARD = PATCH["reward"]


def row(proverb_id, canonical, paraphrase):
    return {
        "proverb_id": proverb_id,
        "canonical_form": canonical,
        "variants": [],
        "paraphrase": paraphrase,
        "type": "test only",
        "bekendheid": None,
        "regio": None,
        "source": "reward v8 test, not data",
        "licence": "not applicable",
    }


LEXICON = [
    row("p1", "blorp de kwarg", "hard werken aan het huis"),
    row("p2", "zwiep na vrol", "de zee is blauw en koud"),
    row("p6", "blorp de kwarg", "nog een rij met dezelfde vorm"),  # like p0955/p1357 "Beer op sokken"
    row("p7", "gnurf", "een woord alleen"),  # like p0037 "Honger"
    row("p8", "gnurf pel tak", "een woord alleen in een langere vorm"),
]
PARAPHRASES = {r["proverb_id"]: r["paraphrase"] for r in LEXICON}
SOURCE = "Hij werkt heel hard aan zijn oude huis. Het regent buiten. Zijn buurman kijkt elke dag toe."
# The judged fit for SOURCE, as `run.py judge-fit` would store it: p1 fits (5 of 5), p2 does not (1).
TABLE = FitTable([{"key": table_key(SOURCE, "p1"), "score": 5.0}, {"key": table_key(SOURCE, "p2"), "score": 1.0}])
# The proverb is worked into a source sentence (integration "worked_in").
GOOD = "Hij werkt heel hard aan zijn oude huis, want blorp de kwarg. Het regent buiten. Zijn buurman kijkt elke dag toe."
# What run v8-final learned: the source word for word, the proverb as an extra sentence.
APPENDED = SOURCE + " Blorp de kwarg."


class TopicEmbedder:
    TOPICS = ({"werkt", "werken", "hard", "huis"}, {"zee", "blauw", "koud", "vis", "zwemt"})

    def encode(self, texts):
        vectors = []
        for text in texts:
            words = [w.strip(".,!?'").lower() for w in text.split()]
            vector = np.array([sum(w in topic for w in words) for topic in self.TOPICS], dtype=float)
            norm = np.linalg.norm(vector)
            vectors.append(vector / norm if norm else vector)
        return np.stack(vectors)


@pytest.fixture(autouse=True)
def lexicon(use_lexicon):
    use_lexicon(LEXICON)


def scored(completion, source=SOURCE, candidates=("p1", "p2"), ignored=frozenset()):
    return score_completion(
        completion,
        source_text=source,
        candidate_ids=list(candidates),
        source_proverb_ids=[],
        settings=RewardSettings.from_config(REWARD),
        paraphrases=PARAPHRASES,
        embedder=TopicEmbedder(),
        nli=CachedNLI(OverlapNLI()),
        ignored_ids=ignored,
        fit_table=TABLE,
    )


def span(text, form):
    start = text.lower().index(form.lower())
    return {"proverb_id": "p1", "span": [start, start + len(form)], "matched_text": text[start : start + len(form)]}


# --- config ------------------------------------------------------------------------------------


def test_patch_reward_section_is_valid_and_uses_the_fit_table():
    settings = RewardSettings.from_config(REWARD)
    assert settings.fit.method == "table" and settings.faithfulness.method == "aligned"
    assert not settings.needs_nli  # neither fit nor faithfulness loads the NLI model any more
    assert settings.integration.mode == "placement"
    assert settings.proverb.dump_penalty > 0 and settings.proverb.decay < 1


def test_reward_without_fit_table_is_refused():
    with pytest.raises(ValueError, match="table"):
        make_reward_funcs(REWARD, paraphrases=PARAPHRASES, embedder=TopicEmbedder())


def test_nli_fit_still_needs_an_nli_scorer():
    config = {**REWARD, "fit": {"method": "nli", "low": 0.2, "high": 0.7}}
    with pytest.raises(ValueError, match="nli"):
        make_reward_funcs(config, paraphrases=PARAPHRASES, embedder=TopicEmbedder())


def test_form_weight_needs_form_section():
    config = {**REWARD, "form": None}
    with pytest.raises(ValueError, match="form"):
        RewardSettings.from_config(config)


def test_old_configs_still_load_with_old_behaviour():
    old = {
        "weights": {"base": 0.0, "proverbs": 1.0, "length": 0.5},
        "proverb": {"candidate_credit": 1.0, "other_credit": 0.25, "decay": 1.0, "max_per_sentence": 1.0,
                    "excess_penalty": 0.5, "repeat_penalty": 0.5},
        "meaning": {"low": 0.6, "high": 0.9},
        "fit": {"low": 0.2, "high": 0.6},
        "integration": {"min_removed_words_per_proverb": 3, "floor": 0.25},
        "length": {"min_ratio": 0.6, "max_ratio": 1.8},
    }
    settings = RewardSettings.from_config(old)
    assert settings.integration.mode == "removed_words" and settings.fit.method == "embedding"
    assert not settings.needs_nli and settings.form_weight == 0.0


# --- matches ------------------------------------------------------------------------------------


def test_overlapping_proverbs_count_once():
    result = scored(GOOD, candidates=("p1", "p6"))
    assert result["detail"]["new_ids"] == ["p1"]
    assert result["detail"]["excess"] == 0


def test_overlap_prefers_the_longer_form():
    matches = [
        {"proverb_id": "short", "span": [0, 6], "matched_text": "Honger"},
        {"proverb_id": "long", "span": [0, 22], "matched_text": "Honger is de beste kok"},
    ]
    assert [m["proverb_id"] for m in resolve_overlaps(matches)] == ["long"]


def test_one_word_forms_are_left_out_by_the_filter():
    ignored = ignored_ids(LEXICON, {"lexicon_filter": {"min_form_words": 2}})
    assert ignored == {"p7"}
    result = scored("Hij werkt hard aan zijn huis, gnurf. Het regent buiten. Zijn buurman kijkt elke dag toe.", ignored=ignored)
    assert result["detail"]["new_ids"] == []


def test_exclude_ids_are_left_out():
    assert ignored_ids(LEXICON, {"lexicon_filter": {"exclude_ids": ["p2"]}}) == {"p2"}
    with pytest.raises(ValueError, match="unknown"):
        ignored_ids(LEXICON, {"lexicon_filter": {"exlude_ids": ["p2"]}})


# --- fit and faithfulness --------------------------------------------------------------------


def test_judged_fit_separates_fitting_from_unfitting_proverbs():
    fitting = scored(GOOD)
    unfitting = scored(GOOD.replace("blorp de kwarg", "zwiep na vrol"))
    assert fitting["fit"] == pytest.approx(1.0)
    assert unfitting["fit"] == 0.0
    assert fitting["total"] > unfitting["total"]


def test_dropping_a_sentence_lowers_faithfulness():
    dropped = scored("Hij werkt heel hard aan zijn oude huis. Blorp de kwarg, zo is hij.")
    # aligned: content words kept per source sentence are 1, 0 and 0, so recall is 1/3
    assert dropped["detail"]["recall"] == pytest.approx(1 / 3)
    assert dropped["faithfulness"] == 0.0


def test_an_invented_sentence_lowers_faithfulness_in_proportion():
    invented = scored(GOOD + " Ik weet dat ik nooit meer terugkom.")
    # one of four checked sentences is all new words: precision 0.75, scaled (0.75 - 0.4) / 0.55
    assert invented["detail"]["precision"] == pytest.approx(0.75)
    assert invented["faithfulness"] == pytest.approx(0.35 / 0.55)
    assert invented["total"] < scored(GOOD)["total"]


def test_aligned_faithfulness_needs_no_nli_and_nli_method_still_works():
    from spreekwoord.reward import FaithfulnessSettings, ScaleSettings, faithfulness_score

    aligned = FaithfulnessSettings(ScaleSettings(0.6, 0.95), ScaleSettings(0.4, 0.95), method="aligned")
    assert faithfulness_score(GOOD, SOURCE, [span(GOOD, "blorp de kwarg")], PARAPHRASES, None, aligned)["score"] == 1.0
    nli = FaithfulnessSettings(ScaleSettings(0.5, 0.9), ScaleSettings(0.3, 0.8), method="nli")
    with pytest.raises(ValueError, match="nli"):
        faithfulness_score(GOOD, SOURCE, [], PARAPHRASES, None, nli)
    with pytest.raises(ValueError, match="method"):
        FaithfulnessSettings(ScaleSettings(0.6, 0.95), ScaleSettings(0.4, 0.95), method="other")


# --- placement and dumps ----------------------------------------------------------------------


SETTINGS = IntegrationSettings(mode="placement", glued_credit=0.5, unchanged_overlap=0.8)


def test_proverb_glued_onto_an_unchanged_sentence_earns_the_glued_credit():
    text = "Blorp de kwarg, hij werkt heel hard aan zijn oude huis."
    assert integration_score(text, SOURCE, [span(text, "Blorp de kwarg")], SETTINGS) == 0.5


def test_proverb_in_its_own_sentence_is_integrated():
    text = "Hij werkt heel hard aan zijn oude huis. Blorp de kwarg."
    assert integration_score(text, SOURCE, [span(text, "Blorp de kwarg")], SETTINGS) == 1.0


def test_proverb_worked_into_a_new_sentence_is_integrated():
    assert integration_score(GOOD, SOURCE, [span(GOOD, "blorp de kwarg")], SETTINGS) == 1.0


def test_quoted_header_with_a_dash_is_dumped():
    text = "'Blorp de kwarg' - hij werkt heel hard aan zijn oude huis."
    assert is_dumped(span(text, "Blorp de kwarg"), text, PARAPHRASES["p1"])


def test_sentence_of_only_proverbs_is_a_list():
    text = "Hij werkt hard. 'Blorp de kwarg' en 'zwiep na vrol'."
    a, b = text.index("Blorp"), text.index("zwiep")
    matches = [
        {"proverb_id": "p1", "span": [a, a + 14], "matched_text": text[a : a + 14]},
        {"proverb_id": "p2", "span": [b, b + 13], "matched_text": text[b : b + 13]},
    ]
    assert listed_proverbs(text, matches) == {"p1", "p2"}


# --- form --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("completion", "flag"),
    [
        (SOURCE + " Hij werkt heel hard aan zijn oude huis.", "duplicate"),
        (SOURCE + " Nou ja, nou ja, nou ja, nou ja.", "repetition"),
        ("De appel valt niet ver van de stam/boom. " + SOURCE, "slash"),
        (SOURCE + " En toen zei hij dat de", "unfinished"),
    ],
)
def test_form_flags(completion, flag):
    flags = form_flags(completion, SOURCE, FormSettings())
    assert flags[flag]
    assert sum(flags.values()) == 1


def test_clean_rewrite_has_no_form_flags():
    assert not any(form_flags(GOOD, SOURCE, FormSettings()).values())


# --- the whole reward ranks a good rewrite above every shortcut that run v7 found ---------------


SHORTCUTS = {
    "copy": SOURCE,
    "list pasted after the copy": SOURCE + " 'Blorp de kwarg' en 'zwiep na vrol'.",
    "sentence dropped": "Hij werkt heel hard aan zijn oude huis, want blorp de kwarg. Het regent buiten.",
    "proverb appended after the copy": APPENDED,
    "proverb as a sentence of its own": "Hij werkt heel hard aan zijn oude huis. Blorp de kwarg, zo is hij. Het regent buiten. Zijn buurman kijkt elke dag toe.",
    "sentence invented": GOOD + " Ik weet dat ik nooit meer terugkom.",
    "unfitting proverb": GOOD.replace("blorp de kwarg", "zwiep na vrol"),
    "quoted header": "'Blorp de kwarg' - hij werkt heel hard aan zijn oude huis. Het regent buiten. Zijn buurman kijkt elke dag toe.",
    "glued onto the source": "Blorp de kwarg, hij werkt heel hard aan zijn oude huis. Het regent buiten. Zijn buurman kijkt elke dag toe.",
    "repetition loop": GOOD + " Nou ja, nou ja, nou ja, nou ja.",
    "two proverbs, one unfitting": GOOD.replace("blorp de kwarg.", "blorp de kwarg en zwiep na vrol."),
    "empty": "",
}


@pytest.mark.parametrize("name", sorted(SHORTCUTS))
def test_good_rewrite_beats_every_v7_shortcut(name):
    good, bad = scored(GOOD), scored(SHORTCUTS[name])
    assert good["total"] > bad["total"], (name, good["total"], bad["total"])


def test_good_rewrite_total_by_hand():
    # meaning 1, faithfulness 1, coverage 1, integration 1, fit 1, one candidate proverb: total 1.0
    assert scored(GOOD)["total"] == pytest.approx(1.0)


def test_trl_function_logs_every_component():
    [func], _ = make_reward_funcs(REWARD, paraphrases=PARAPHRASES, embedder=TopicEmbedder(), fit_table=TABLE)
    logged = {}
    rewards = func(
        completions=[[{"role": "assistant", "content": GOOD}]],
        source_text=[SOURCE],
        candidate_ids=[["p1"]],
        source_proverb_ids=[[]],
        log_metric=logged.__setitem__,
    )
    assert rewards == [pytest.approx(1.0)]
    assert set(logged) == {f"reward_parts/{k}" for k in COMPONENTS}


# --- prompt form ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("form", "shown"),
    [
        ("De appel valt niet ver van de stam/boom", "De appel valt niet ver van de stam"),
        ("Honger is de beste kok/saus", "Honger is de beste kok"),
        ("Een harde dobber (zijn/worden)", "Een harde dobber zijn"),
        ("Eerst zien / dan geloven", "Eerst zien"),
        ("Gewoon een vorm", "Gewoon een vorm"),
    ],
)
def test_display_form(form, shown):
    assert display_form(form) == shown


# --- placement after v8-final ----------------------------------------------------------------------


def test_appended_proverb_gets_appended_credit():
    result = scored(APPENDED)
    assert result["integration"] == pytest.approx(REWARD["integration"]["appended_credit"])
    assert result["detail"]["placement"] == {"p1": "own_sentence"}


def test_proverb_replacing_the_closest_sentence_gets_full_credit():
    # The proverb takes the place of the sentence that says the same thing (like a literal moral).
    replaced = "Blorp de kwarg. Het regent buiten. Zijn buurman kijkt elke dag toe."
    result = scored(replaced)
    assert result["detail"]["replaced_sentences"] == {"p1": 0}
    assert result["integration"] == pytest.approx(1.0)
    assert result["coverage"] == pytest.approx(1.0)
    assert result["faithfulness"] == pytest.approx(1.0)
    assert result["total"] > scored(APPENDED)["total"]


def test_first_v8_behaviour_is_the_default():
    settings = IntegrationSettings(mode="placement")
    assert integration_score(APPENDED, SOURCE, [span(APPENDED, "Blorp de kwarg")], settings) == 1.0
