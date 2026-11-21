"""Reward v9, mode insert (AGENTS.md rule 6): exact copy plus the proverb as a sentence of its own.

Nonsense proverbs and hand-made tables, so every number can be worked out by hand and nothing here
can be mistaken for data or results.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from spreekwoord.insertion import (
    InsertSettings,
    PlaceTable,
    best_choice,
    describe_slot,
    parse,
    place_key,
    render,
    slots,
)
from spreekwoord.judge import (
    FitTable,
    build_place_messages,
    build_place_rank_messages,
    judge_places,
    place_table_path,
    table_key,
)
from spreekwoord.reward import RewardSettings, make_reward_funcs, score_completion

REPO = Path(__file__).resolve().parents[1]
V9 = yaml.safe_load((REPO / "configs" / "train.v9.patch.yaml").read_text("utf-8"))
REWARD = V9["reward"]


def row(proverb_id, canonical, paraphrase):
    return {
        "proverb_id": proverb_id,
        "canonical_form": canonical,
        "variants": [],
        "paraphrase": paraphrase,
        "type": "test only",
        "bekendheid": None,
        "regio": None,
        "source": "insertion test, not data",
        "licence": "not applicable",
    }


LEXICON = [
    row("p1", "blorp de kwarg", "hard werken aan het huis"),
    row("p2", "zwiep na vrol", "de zee is blauw en koud"),
]
SOURCE = "Hij werkt heel hard aan zijn oude huis. Het regent buiten. Hard werken loont altijd."
# p1 fits (5 of 5), p2 does not (1). For p1, the end and replacing the moral are the best places.
FIT = FitTable([{"key": table_key(SOURCE, "p1"), "score": 5.0}, {"key": table_key(SOURCE, "p2"), "score": 1.0}])
PLACE_SCORES = {"ins0": 1.0, "ins1": 4.0, "ins2": 2.0, "ins3": 5.0, "rep0": 1.0, "rep1": 1.0, "rep2": 5.0}
PLACE = PlaceTable(
    [{"key": place_key(SOURCE, pid, slot), "score": score} for pid in ("p1", "p2") for slot, score in PLACE_SCORES.items()]
)
SETTINGS = RewardSettings.from_config(REWARD)


@pytest.fixture(autouse=True)
def lexicon(use_lexicon):
    use_lexicon(LEXICON)


def scored(completion, source=SOURCE, candidates=("p1", "p2"), in_source=()):
    return score_completion(
        completion,
        source_text=source,
        candidate_ids=list(candidates),
        source_proverb_ids=list(in_source),
        settings=SETTINGS,
        paraphrases={r["proverb_id"]: r["paraphrase"] for r in LEXICON},
        embedder=None,
        fit_table=FIT,
        place_table=PLACE,
    )


# --- slots and rendering -------------------------------------------------------------------------


def test_slots_and_render():
    assert slots(SOURCE) == ["ins0", "ins1", "ins2", "ins3", "rep0", "rep1", "rep2"]
    assert slots(SOURCE, allow_replace=False) == ["ins0", "ins1", "ins2", "ins3"]
    assert render(SOURCE, "blorp de kwarg", "ins1") == (
        "Hij werkt heel hard aan zijn oude huis. Blorp de kwarg. Het regent buiten. Hard werken loont altijd."
    )
    assert render(SOURCE, "blorp de kwarg", "rep2").endswith("Het regent buiten. Blorp de kwarg.")
    assert describe_slot(SOURCE, "ins1") == "tussen zin 1 en zin 2"
    assert describe_slot(SOURCE, "ins3") == "achteraan, na de laatste zin"
    with pytest.raises(ValueError):
        render(SOURCE, "blorp de kwarg", "rep3")


# --- the gate -----------------------------------------------------------------------------------


@pytest.mark.parametrize("slot", ["ins0", "ins1", "ins2", "ins3", "rep0", "rep1", "rep2"])
def test_every_rendered_slot_parses_back(slot):
    any_sentence = InsertSettings.from_config({**REWARD, "allow_replace": True})
    result = parse(render(SOURCE, "blorp de kwarg", slot), SOURCE, any_sentence)
    assert result["valid"], result["problems"]
    assert [(e["proverb_id"], e["slot"]) for e in result["events"]] == [("p1", slot)]


def test_case_spaces_and_quotes_do_not_break_the_gate():
    text = "Hij werkt heel hard aan zijn oude  huis. 'Blorp de kwarg.' Het regent buiten. Hard werken loont altijd!"
    result = parse(text, SOURCE, SETTINGS)
    assert result["valid"] and result["events"][0]["slot"] == "ins1"


@pytest.mark.parametrize(
    ("name", "completion"),
    [
        ("word changed", "Hij werkt heel hard aan zijn nieuwe huis. Het regent buiten. Hard werken loont altijd. Blorp de kwarg."),
        ("sentence dropped", "Hij werkt heel hard aan zijn oude huis. Hard werken loont altijd. Blorp de kwarg."),
        ("sentence invented", SOURCE + " Ik kom nooit meer terug."),
        ("glued with a comma", "Hij werkt heel hard aan zijn oude huis, blorp de kwarg. Het regent buiten. Hard werken loont altijd."),
        ("words around the proverb", SOURCE + " Zoals men zegt: blorp de kwarg."),
        ("two proverbs in one sentence", SOURCE + " Blorp de kwarg en zwiep na vrol."),
        ("repetition loop", SOURCE + " Blorp de kwarg. Nou ja, nou ja, nou ja."),
    ],
)
def test_the_gate_refuses(name, completion):
    result = scored(completion)
    assert not result["detail"]["valid"], name
    assert -0.5 <= result["total"] <= -0.25, (name, result["total"])


def test_a_near_copy_costs_less_than_a_free_rewrite():
    near = scored("Hij werkt heel hard aan zijn nieuwe huis. Het regent buiten. Hard werken loont altijd. Blorp de kwarg.")
    free = scored("Hij zwoegt op zijn huis terwijl het giet. Blorp de kwarg.")
    assert near["total"] > free["total"]


def test_v9_only_replaces_the_last_sentence():
    assert SETTINGS.allow_replace == "last"
    assert slots(SOURCE, "last") == ["ins0", "ins1", "ins2", "ins3", "rep2"]
    assert parse(render(SOURCE, "blorp de kwarg", "rep2"), SOURCE, SETTINGS)["valid"]
    assert not parse(render(SOURCE, "blorp de kwarg", "rep1"), SOURCE, SETTINGS)["valid"]


def test_replacing_needs_allow_replace():
    strict = InsertSettings.from_config({**REWARD, "allow_replace": False})
    assert not parse(render(SOURCE, "blorp de kwarg", "rep2"), SOURCE, strict)["valid"]
    assert parse(render(SOURCE, "blorp de kwarg", "ins3"), SOURCE, strict)["valid"]


# --- the credit ---------------------------------------------------------------------------------


def test_total_is_fit_times_place():
    # fit 5 -> 1.0. Place relative to the best place (5 -> 1.0): 4 -> 0.75 -> (0.75-0.6)/0.4 = 0.375,
    # 2 -> 0.25 -> 0.0
    assert scored(render(SOURCE, "blorp de kwarg", "ins3"))["total"] == pytest.approx(1.0)
    assert scored(render(SOURCE, "blorp de kwarg", "ins1"))["total"] == pytest.approx(0.375)
    assert scored(render(SOURCE, "blorp de kwarg", "rep2"))["total"] == pytest.approx(1.0)
    assert scored(render(SOURCE, "blorp de kwarg", "ins2"))["total"] == pytest.approx(0.0)
    assert scored(render(SOURCE, "zwiep na vrol", "ins3"))["total"] == pytest.approx(0.0)  # does not fit


def test_copy_is_zero_and_empty_is_minus_one():
    assert scored(SOURCE)["total"] == 0.0 and scored(SOURCE)["detail"]["valid"]
    assert scored("")["total"] == -1.0


def test_a_second_proverb_is_excess():
    two = SOURCE + " Blorp de kwarg. Zwiep na vrol."
    result = scored(two)
    assert result["detail"]["valid"] and result["detail"]["excess"] == 1
    assert result["total"] == pytest.approx(1.0 - 1.0)


def test_a_place_missing_from_the_table_earns_nothing():
    other = "Een heel andere tekst over iets. Nog een zin."
    result = scored(render(other, "blorp de kwarg", "ins2"), source=other)
    assert result["detail"]["valid"] and result["total"] == 0.0 and result["detail"]["missing_place"] == ["p1"]


def test_best_choice_is_the_table_maximum():
    best = best_choice(SOURCE, ["p1", "p2"], SETTINGS, FIT, PLACE)
    assert best["proverb_id"] == "p1" and best["slot"] == "ins3" and best["credit"] == 1.0


def test_best_choice_breaks_saturated_ties_on_the_judge_scores():
    # Absolute scale 0.25/0.75: places rated 4 and 5 both earn 1.0. The 5 must win, not the first slot.
    absolute = InsertSettings.from_config({**REWARD, "place": {"low": 0.25, "high": 0.75}})
    assert credit_of("ins1", absolute) == credit_of("ins3", absolute) == 1.0
    assert best_choice(SOURCE, ["p1", "p2"], absolute, FIT, PLACE)["slot"] == "ins3"


def credit_of(slot, settings):
    from spreekwoord.insertion import credit

    return credit(SOURCE, "p1", slot, settings, FIT, PLACE)["credit"]
    assert best_choice("Onbekend. Tekst.", ["p1"], SETTINGS, FIT, PLACE) is None


def test_trl_function_needs_a_place_table_and_logs_every_part():
    with pytest.raises(ValueError, match="place table"):
        make_reward_funcs(REWARD, paraphrases={}, embedder=None, fit_table=FIT)
    [func], _ = make_reward_funcs(REWARD, paraphrases={}, embedder=None, fit_table=FIT, place_table=PLACE)
    logged = {}
    rewards = func(
        completions=[[{"role": "assistant", "content": render(SOURCE, "blorp de kwarg", "ins3")}]],
        source_text=[SOURCE],
        candidate_ids=[["p1", "p2"]],
        source_proverb_ids=[[]],
        log_metric=logged.__setitem__,
    )
    assert rewards == [pytest.approx(1.0)]
    assert logged["reward_parts/faithfulness"] == 1.0  # the gate


# --- the place judge ----------------------------------------------------------------------------


class FakeJudge:
    def __init__(self):
        self.calls = []

    def score_messages(self, conversations):
        self.calls.extend(conversations)
        return [{"score": 4.0 if "achteraan" in c[-1]["content"] else 2.0, "probs": [0, 0, 0, 1, 0], "mass": 1.0}
                for c in conversations]


def test_place_prompt_shows_the_rendered_text():
    messages = build_place_messages(SOURCE, "blorp de kwarg", "hard werken", "ins1")
    assert "Blorp de kwarg. Het regent buiten." in messages[-1]["content"]
    assert "tussen zin 1 en zin 2" in messages[-1]["content"]


def test_judge_places_writes_resumes_and_loads():
    config = {"fit_judge": {"model": "fake", "table": "t"},
              "reward": {**REWARD, "place": {**REWARD["place"], "method": "score"}}}
    lexicon = {r["proverb_id"]: r for r in LEXICON}
    items = [(SOURCE, "p1", s) for s in slots(SOURCE)]
    judge = FakeJudge()
    path, counts = judge_places(items, lexicon, config, judge=judge, progress=False)
    assert path == place_table_path(config) and path.parent.name == "place_table" and path.name == "t-place.jsonl"
    assert counts["new"] == 7
    _, counts = judge_places(items, lexicon, config, judge=FakeJudge(), progress=False)
    assert counts["new"] == 0
    table = PlaceTable.load(path)
    assert table.get(SOURCE, "p1", "ins3") == 0.75 and table.get(SOURCE, "p1", "ins1") == 0.25


def test_v9_config_is_built_on_v8(tmp_path):
    import subprocess
    import sys

    out = tmp_path / "train.v9.yaml"
    base = REPO / "configs" / "train.yaml"
    if not base.exists():
        pytest.skip("configs/train.yaml is not in this checkout")
    subprocess.run(
        [sys.executable, str(REPO / "scripts" / "make_v8_config.py"), "--patch", str(REPO / "configs" / "train.v8.patch.yaml"),
         "--patch", str(REPO / "configs" / "train.v9.patch.yaml"), "--out", str(out)],
        check=True,
    )
    config = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert config["run_name"] == "qwen2.5-1.5b-grpo-v9" and config["reward"]["mode"] == "insert"
    assert config["fit_judge"]["table"] == "qwen2.5-7b-fit-v1"  # the v8 fit table
    assert config["retrieval"]["rerank"]["method"] == "table"
    assert config["grpo"]["mask_truncated_completions"] is False
    assert "letterlijk" in config["prompt"]["user"]


# --- place by ranking ---------------------------------------------------------------------------


def test_rank_prompt_shows_every_place_as_a_whole_version():
    order = slots(SOURCE)
    messages, label_to_slot = build_place_rank_messages(SOURCE, "blorp de kwarg", "hard werken", order)
    text = messages[-1]["content"]
    assert label_to_slot == dict(zip("ABCDEFG", order))
    assert "[A] Blorp de kwarg. Hij werkt heel hard" in text
    assert "[D] Hij werkt heel hard aan zijn oude huis. Het regent buiten. Hard werken loont altijd. Blorp de kwarg." in text
    assert "7 versies" in text
    _, reverse = build_place_rank_messages(SOURCE, "blorp de kwarg", "hard werken", order[::-1])
    assert reverse["A"] == "rep2" and reverse["G"] == "ins0"


class RankJudge:
    """Picks the place at the end of the text, whatever its letter; `biased` always says A."""

    def __init__(self, biased=False):
        self.biased, self.calls = biased, 0

    def choose(self, conversations, labels, prefix=""):
        assert prefix == "["
        import re

        out = []
        for messages in conversations:
            self.calls += 1
            versions = dict(re.findall(r"^\[([A-Z])\] (.*)$", messages[-1]["content"], flags=re.M))
            end = [l for l, t in versions.items() if t.endswith("altijd. Blorp de kwarg.")]
            pick = "A" if self.biased else end[0]
            out.append([0.9 if label == pick else 0.1 / (len(labels) - 1) for label in labels])
        return out


def test_rank_judge_averages_both_orders():
    config = {"fit_judge": {"model": "fake", "table": "t"}, "reward": REWARD}
    lexicon = {r["proverb_id"]: r for r in LEXICON}
    items = [(SOURCE, "p1", s) for s in slots(SOURCE)]
    judge = RankJudge()
    path, counts = judge_places(items, lexicon, config, judge=judge, progress=False)
    assert path.name == "t-place-rank-v4.jsonl" and counts == {"asked": 1, "new": 1, "already": 0}
    assert judge.calls == 2  # one pair, two orders
    table = PlaceTable.load(path)
    assert table.get(SOURCE, "p1", "ins3") == pytest.approx(0.9 / (0.9 + 6 * 0.1 / 6), rel=0.01)
    assert table.best(SOURCE, "p1") == table.get(SOURCE, "p1", "ins3")
    assert judge_places(items, lexicon, config, judge=RankJudge(), progress=False)[1]["new"] == 0


def test_letter_bias_is_spread_over_two_places():
    config = {"fit_judge": {"model": "fake", "table": "b"}, "reward": REWARD}
    lexicon = {r["proverb_id"]: r for r in LEXICON}
    path, _ = judge_places([(SOURCE, "p1", "ins0")], lexicon, config, judge=RankJudge(biased=True), progress=False)
    table = PlaceTable.load(path)
    # A is ins0 in one order and rep2 in the other: neither gets the full 0.9.
    assert table.get(SOURCE, "p1", "ins0") == pytest.approx(table.get(SOURCE, "p1", "rep2"))
    assert table.get(SOURCE, "p1", "ins0") < 0.5
