"""Reward v10, mode choice (AGENTS.md rule 6): a short answer, shuffled candidates, relative fit.

Nonsense proverbs and hand-made tables, so every number can be worked out by hand and nothing here
can be mistaken for data or results.
"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest
import yaml

from spreekwoord.choice import (
    ChoiceSettings,
    best_choice,
    choice_metrics,
    format_answer,
    insertion_slot,
    parse_answer,
    read_answer,
    render_answer,
    slot_name,
)
from spreekwoord.examples import build_examples, candidate_options
from spreekwoord.judge import FitTable, table_key
from spreekwoord.prompts import build_messages
from spreekwoord.reward import RewardSettings, make_reward_funcs, score_completion
from spreekwoord.semantic import build_embedder

REPO = Path(__file__).resolve().parents[1]
V10 = yaml.safe_load((REPO / "configs" / "train.v10.patch.yaml").read_text("utf-8"))
SLOTS = ("start", "before_last", "end", "replace_last")


def row(proverb_id, canonical, paraphrase):
    return {
        "proverb_id": proverb_id,
        "canonical_form": canonical,
        "variants": [],
        "paraphrase": paraphrase,
        "type": "test only",
        "bekendheid": None,
        "regio": None,
        "source": "choice test, not data",
        "licence": "not applicable",
    }


LEXICON = [
    row("p1", "blorp de kwarg", "wie grompelt met zorg wint de knaf"),
    row("p2", "zwiep na vrol", "snabbel nooit over de trap"),
    row("p3", "knor zaf", "de pel is altijd gnurf"),
]
FORMS = {"p1": "Blorp de kwarg", "p2": "Zwiep na vrol", "p3": "Knor zaf"}
# The last sentence repeats p1's meaning word for word: the moral for p1.
SOURCE = "Zij werkt in de tuin. Het regent zacht. Wie grompelt met zorg wint de knaf."
CANDIDATES = ["p2", "p1", "p3"]
# Judge scores 1-5 -> fit (s-1)/4: p1 5 -> 1.0, p2 4.6 -> 0.9, p3 2 -> 0.25 (a misfit, below 0.5).
FIT = FitTable([
    {"key": table_key(SOURCE, "p1"), "score": 5.0},
    {"key": table_key(SOURCE, "p2"), "score": 4.6},
    {"key": table_key(SOURCE, "p3"), "score": 2.0},
])
PARAPHRASES = {r["proverb_id"]: r["paraphrase"] for r in LEXICON}


@pytest.fixture(autouse=True)
def lexicon(use_lexicon):
    use_lexicon(LEXICON)


def settings(place=None, **changes):
    reward = copy.deepcopy(V10["reward"])
    if place is not None:
        reward["place"] = place
    reward.update(changes)
    return RewardSettings.from_config(reward)


def score(answer, s=None, **kwargs):
    return score_completion(
        answer,
        source_text=SOURCE,
        candidate_ids=CANDIDATES,
        source_proverb_ids=[],
        settings=s or settings({"method": "none"}),
        paraphrases=PARAPHRASES,
        embedder=build_embedder({"backend": "hashing"}),
        fit_table=FIT,
        **kwargs,
    )


# --- the answer -------------------------------------------------------------------------------------


def test_answer_round_trip():
    for index in (1, 2, 3):
        for slot in SLOTS:
            assert parse_answer(format_answer(index, slot), 3, SLOTS) == {"kind": "choice", "index": index, "slot": slot}
    assert parse_answer(format_answer(None), 3, SLOTS) == {"kind": "none"}


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "Blorp de kwarg",
        "Spreekwoord: 4\nPlek: achteraan",  # not in the list of 3
        "Spreekwoord: 0\nPlek: achteraan",
        "Spreekwoord: 2",  # no place
        "Spreekwoord: 2\nPlek: ergens",
        "Spreekwoord: 2\nPlek: achteraan\nOmdat het past.",  # explanation
        "Spreekwoord: geen\nPlek: achteraan",
        "Plek: achteraan\nSpreekwoord: 2",
    ],
)
def test_anything_else_is_unparsed(answer):
    assert parse_answer(answer, 3, SLOTS)["kind"] == "unparsed"


def test_small_variations_in_layout_are_read():
    assert parse_answer("  **Spreekwoord:** 2 \n\n plek:  Achteraan. ", 3, SLOTS)["slot"] == "end"
    assert parse_answer("Spreekwoord: 1\nPlek: in plaats van de laatste zin", 3, SLOTS)["slot"] == "replace_last"


def test_a_place_outside_the_configured_slots_is_unparsed():
    assert parse_answer("Spreekwoord: 1\nPlek: vooraan", 3, ("end", "replace_last"))["kind"] == "unparsed"


def test_slots_map_to_insertion_slots_and_back():
    n = 3
    assert [insertion_slot(s, n) for s in SLOTS] == ["ins0", "ins2", "ins3", "rep2"]
    assert [slot_name(insertion_slot(s, n), n) for s in SLOTS] == list(SLOTS)
    assert slot_name("ins1", 4) == "other" and slot_name("rep0", 4) == "other"


def test_render_puts_the_proverb_as_its_own_sentence():
    s = settings({"method": "none"})
    end = render_answer("Spreekwoord: 2\nPlek: achteraan", SOURCE, CANDIDATES, FORMS, s)
    assert end == SOURCE + " Blorp de kwarg."
    replaced = render_answer("Spreekwoord: 2\nPlek: vervang de laatste zin", SOURCE, CANDIDATES, FORMS, s)
    assert replaced == "Zij werkt in de tuin. Het regent zacht. Blorp de kwarg."
    before = render_answer("Spreekwoord: 1\nPlek: voor de laatste zin", SOURCE, CANDIDATES, FORMS, s)
    assert before == "Zij werkt in de tuin. Het regent zacht. Zwiep na vrol. Wie grompelt met zorg wint de knaf."
    assert render_answer("Spreekwoord: geen", SOURCE, CANDIDATES, FORMS, s) == SOURCE
    assert render_answer("onzin", SOURCE, CANDIDATES, FORMS, s) == SOURCE


# --- the reward -------------------------------------------------------------------------------------


def test_relative_fit_separates_two_good_candidates():
    # Absolute scale (low 0.25, high 0.75): p1 and p2 would both be 1.0. Relative (low 0.8): 1.0 and
    # (0.9 / 1.0 - 0.8) / 0.2 = 0.5.
    best = score("Spreekwoord: 2\nPlek: achteraan")
    second = score("Spreekwoord: 1\nPlek: achteraan")
    assert best["total"] == pytest.approx(1.0)
    assert second["total"] == pytest.approx(0.5)


def test_absolute_fit_still_ties_as_before():
    s = settings({"method": "none"}, fit={"method": "table", "relative": False, "low": 0.25, "high": 0.75})
    assert score("Spreekwoord: 2\nPlek: achteraan", s)["total"] == score("Spreekwoord: 1\nPlek: achteraan", s)["total"] == 1.0


def test_misfit_costs_none_is_zero_and_unreadable_costs_most():
    misfit = score("Spreekwoord: 3\nPlek: achteraan")
    assert misfit["total"] == pytest.approx(-0.2) and misfit["detail"]["choice"]["misfit"]
    assert score("Spreekwoord: geen")["total"] == 0.0
    assert score("Blorp de kwarg")["total"] == -1.0
    assert score("")["total"] == -1.0
    # A good choice beats saying nothing, which beats a misfit, which beats an unreadable answer.
    order = [score(a)["total"] for a in ("Spreekwoord: 2\nPlek: achteraan", "Spreekwoord: geen",
                                         "Spreekwoord: 3\nPlek: achteraan", "Blorp de kwarg")]
    assert order == sorted(order, reverse=True)


def test_a_pair_missing_from_the_fit_table_counts_as_misfit():
    result = score_completion(
        "Spreekwoord: 1\nPlek: achteraan", source_text=SOURCE, candidate_ids=["p9"], source_proverb_ids=[],
        settings=settings({"method": "none"}), paraphrases=PARAPHRASES, embedder=None, fit_table=FIT,
    )
    assert result["total"] == pytest.approx(-0.2)


def test_rule_rewards_replacing_the_moral():
    s = settings()  # the v10 rule
    embedder = build_embedder({"backend": "hashing"})
    replaced = score("Spreekwoord: 2\nPlek: vervang de laatste zin", s)
    end = score("Spreekwoord: 2\nPlek: achteraan", s)
    assert replaced["detail"]["choice"]["is_moral"] is True
    assert replaced["total"] == pytest.approx(1.0) and end["total"] == pytest.approx(0.6)
    best = best_choice(SOURCE, CANDIDATES, s, fit_table=FIT, paraphrases=PARAPHRASES, embedder=embedder)
    assert (best["index"], best["slot"]) == (2, "replace_last")
    # p2's meaning is not in the last sentence: no moral, so replacing it earns nothing.
    other = score("Spreekwoord: 1\nPlek: vervang de laatste zin", s)
    assert other["detail"]["choice"]["is_moral"] is False and other["total"] == 0.0


def test_best_choice_is_none_when_nothing_fits():
    only_misfit = best_choice(SOURCE, ["p3"], settings({"method": "none"}), fit_table=FIT)
    assert only_misfit is None
    assert format_answer(None) == "Spreekwoord: geen"


def test_full_text_is_read_only_when_allowed():
    text = SOURCE + " Blorp de kwarg."
    assert score(text)["total"] == -1.0  # training: a text is not an answer
    as_text = score(text, allow_text=True)
    assert as_text["detail"]["choice"]["kind"] == "text"
    assert as_text["detail"]["choice"]["slot_name"] == "end"
    assert as_text["total"] == pytest.approx(1.0)
    copied = read_answer(SOURCE, SOURCE, CANDIDATES, settings({"method": "none"}), allow_text=True)
    assert copied["kind"] == "none"


def test_training_reward_and_logged_shares():
    logged = {}
    funcs, weights = make_reward_funcs(
        V10["reward"] | {"place": {"method": "none"}}, paraphrases=PARAPHRASES,
        embedder=build_embedder({"backend": "hashing"}), fit_table=FIT,
    )
    answers = ["Spreekwoord: 2\nPlek: achteraan", "Spreekwoord: 1\nPlek: achteraan", "Spreekwoord: geen", "zomaar iets"]
    completions = [[{"role": "assistant", "content": a}] for a in answers]
    totals = funcs[0](completions, [SOURCE] * 4, [CANDIDATES] * 4, [[]] * 4,
                      log_metric=lambda k, v: logged.__setitem__(k, v))
    assert totals == pytest.approx([1.0, 0.5, 0.0, -1.0])
    assert weights == [1.0]
    assert logged["choice/unparsed"] == 0.25 and logged["choice/none"] == 0.25
    assert logged["choice/best_fit"] == 0.5 and logged["choice/first_candidate"] == 0.5


def test_choice_metrics_without_choice_details_is_empty():
    assert choice_metrics([{"detail": {}}]) == {}


def test_unknown_keys_are_refused():
    with pytest.raises(ValueError, match="unknown"):
        settings(place={"method": "rule", "moral": 0.5})
    with pytest.raises(ValueError, match="slots"):
        settings(slots=["end", "middle"])
    with pytest.raises(ValueError, match="unknown"):
        RewardSettings.from_config(V10["reward"] | {"max_proverbs": 2})


# --- candidates and prompt --------------------------------------------------------------------------


class FakeRetriever:
    top_k = 3

    def __init__(self, ranking, pool, fit_table=None):
        self._ranking, self._pool, self.fit_table = ranking, pool, fit_table
        self._by_id = {r["proverb_id"]: r for r in LEXICON}

    def ranked(self, text, exclude=()):
        return [p for p in self._ranking if p not in exclude]

    def pool(self, text, exclude=()):
        return [p for p in self._pool if p not in exclude]

    def entry(self, pid):
        return self._by_id[pid]


ROWS = [{"text_id": f"t{i}", "text": SOURCE} for i in range(30)]
PROMPT = {"system": "", "user": "{candidates}\n{text}", "candidate_style": "numbered"}


def test_shuffle_is_fixed_per_text_and_spreads_the_best_candidate():
    retriever = FakeRetriever(["p1", "p2", "p3"], [])
    first = build_examples(ROWS, retriever, PROMPT, shuffle_seed=13)
    again = build_examples(ROWS, retriever, PROMPT, shuffle_seed=13)
    assert [e["candidate_ids"] for e in first] == [e["candidate_ids"] for e in again]
    positions = {e["candidate_ids"].index("p1") for e in first}
    assert positions == {0, 1, 2}  # the best-ranked proverb is not always number 1
    # The prompt numbers the candidates in the stored order.
    example = first[0]
    assert f'1. "{FORMS[example["candidate_ids"][0]].lower()}"' in example["prompt"][-1]["content"]
    unshuffled = build_examples(ROWS, retriever, PROMPT)
    assert all(e["candidate_ids"] == ["p1", "p2", "p3"] for e in unshuffled)


def test_decoys_are_judged_misfits_from_the_pool():
    retriever = FakeRetriever(["p1", "p2"], ["p1", "p2", "p3"], fit_table=FIT)
    stats = {}
    examples = build_examples(ROWS, retriever, PROMPT, decoys={"share": 0.5, "max_fit": 0.5, "seed": 0}, stats=stats)
    with_decoy = [e for e in examples if "p3" in e["candidate_ids"]]
    assert stats["decoys"] == len(with_decoy) and 5 < len(with_decoy) < 25
    assert all(len(e["candidate_ids"]) == 3 for e in with_decoy)
    # Without a fit table nothing can be called a misfit, so there are no decoys.
    none = build_examples(ROWS, FakeRetriever(["p1"], ["p1", "p3"]), PROMPT, decoys={"share": 1.0, "max_fit": 0.5, "seed": 0})
    assert all(e["candidate_ids"] == ["p1"] for e in none)


def test_candidate_options_from_the_config():
    config = {"retrieval": V10["retrieval"] | {"rerank": {"min_fit": 0.5}}}
    assert candidate_options(config, "dev") == {"shuffle_seed": 13}
    train = candidate_options(config, "train")
    assert train["decoys"] == {"share": 0.25, "max_fit": 0.5, "seed": 13}
    assert candidate_options({"retrieval": {}}, "train") == {}
    with pytest.raises(ValueError, match="unknown"):
        candidate_options({"retrieval": {"decoys": {"aandeel": 0.2}}}, "train")


def test_v10_prompt_lists_the_configured_places():
    user = V10["prompt"]["user"]
    from spreekwoord.choice import SLOT_WORDS

    for slot in V10["reward"]["slots"]:
        assert f"- {SLOT_WORDS[slot]}" in user
    messages = build_messages(SOURCE, LEXICON, V10["prompt"])
    assert "1. \"blorp de kwarg\"" in messages[-1]["content"] and "{" not in messages[-1]["content"]


def test_make_config_merges_lora_generation_and_smoke():
    spec = importlib.util.spec_from_file_location("make_v8_config", REPO / "scripts" / "make_v8_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = {"run_name": "x", "lora": {"r": 8, "bias": "none"}, "generation": {"batch_size": 4, "max_new_tokens": 384},
            "grpo": {"steps_per_generation": 2, "beta": 0.04},
            "smoke": {"train_limit": 8, "grpo": {"max_steps": 2}}}
    result = module.apply_patch(base, V10, with_prompt=False)
    assert result["lora"]["r"] == 16 and result["lora"]["bias"] == "none"
    assert result["generation"] == {"batch_size": 4, "max_new_tokens": 32}
    assert result["grpo"]["steps_per_generation"] is None and result["grpo"]["beta"] == 0.0
    assert result["smoke"]["grpo"]["max_steps"] == 2 and result["smoke"]["grpo"]["num_generations"] == 4
    assert result["smoke"]["train_limit"] == 8 and result["sft"]["epochs"] == 4
    assert result["reward"]["mode"] == "choice" and result["run_name"] == "qwen2.5-1.5b-grpo-v10.2"


def test_moral_summary_shows_the_share_per_threshold():
    from spreekwoord.choice import moral_summary

    checks = [{"similarity": s, "last_is_most_similar": m} for s, m in [(0.2, True), (0.4, True), (0.6, True), (0.6, False)]]
    summary = moral_summary(checks, thresholds=(0.3, 0.5))
    assert summary["n"] == 4 and summary["last_is_most_similar"] == 0.75
    assert summary["share_moral_at"] == {0.3: 0.5, 0.5: 0.25}
    assert moral_summary([]) == {}


def test_moral_check_ranks_rules_against_the_answers(tmp_path):
    import json

    from spreekwoord.moral import agreement, moral_check_sheet, read_answers

    # Made-up answers and similarities: "ja" exactly where the similarity is 0.5 or more.
    sims = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.15, 0.55]
    lines = ["nr;tekst;moraal"] + [f"{i};blorp;{'ja' if s >= 0.5 else 'nee'}" for i, s in enumerate(sims, start=1)]
    lines.append("13;blorp;")  # left empty: not counted
    (tmp_path / "moraal.csv").write_text("\n".join(lines), encoding="utf-8-sig")
    key = [{"nr": i, "reward_similarity": s, "reward_most_similar": i % 2 == 0} for i, s in enumerate(sims, start=1)]
    key.append({"nr": 13, "reward_similarity": 0.9, "reward_most_similar": True})
    (tmp_path / "key.json").write_text(json.dumps(key), encoding="utf-8")
    assert len(read_answers(tmp_path / "moraal.csv")) == 12
    _, report = moral_check_sheet(tmp_path)
    assert next(iter(report["rules"].values()))["accuracy"] == 1.0  # best first
    assert report["rules"]["reward, drempel 0.5"]["accuracy"] == 1.0
    assert report["rules"]["reward, drempel 0.5, meest gelijkend"]["accuracy"] < 1.0
    assert report["rules"]["altijd moraal"]["share_predicted"] == 1.0
    assert agreement([True, False], [True, True]) == {"accuracy": 0.5, "precision": 0.5, "recall": 1.0, "share_predicted": 1.0}
    (tmp_path / "moraal.csv").write_text("nr;moraal\n1;misschien", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="ja of nee"):
        read_answers(tmp_path / "moraal.csv")


def test_prompt_can_show_the_last_sentence():
    messages = build_messages(SOURCE, LEXICON, V10["prompt"])
    assert messages[-1]["content"].rstrip().endswith("Wie grompelt met zorg wint de knaf.")
    assert "{last_sentence}" not in messages[-1]["content"]
    plain = build_messages(SOURCE, LEXICON, {"user": "{candidates}\n{text}"})
    assert plain[-1]["content"].count("Wie grompelt") == 1


def test_sft_and_grpo_get_disjoint_train_texts():
    from spreekwoord.sft import split_part

    rows = [{"text_id": f"t{i}"} for i in range(200)]
    config = {"sft": {"text_share": 0.5, "split_seed": 13}}
    sft, grpo = split_part(rows, config, "sft"), split_part(rows, config, "grpo")
    assert {r["text_id"] for r in sft}.isdisjoint(r["text_id"] for r in grpo)
    assert len(sft) + len(grpo) == 200 and 70 < len(sft) < 130
    assert split_part(rows, config, "sft") == sft  # fixed by text_id and seed
    assert split_part(rows, {"sft": {"text_share": 0}}, "grpo") == rows
    assert split_part(rows, {}, "sft") == rows
    with pytest.raises(ValueError):
        split_part(rows, {"sft": {"text_share": 1.5}}, "sft")
