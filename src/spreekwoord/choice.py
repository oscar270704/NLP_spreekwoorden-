"""Reward v10 (`reward.mode: choice`): the policy names its choice, and code writes the text.

The answer is two short lines:

    Spreekwoord: 2
    Plek: achteraan

or the single line `Spreekwoord: geen`. The number is the candidate's number in the prompt (the
order of candidate_ids, shuffled per text, see examples.candidate_options); the place is one of the
names in `reward.slots`. `render_answer` puts the proverb as a sentence of its own into the source
with insertion.render, so every parsed answer is a valid text: nothing can be dropped, changed or
invented, and v9's 384-token copy shrinks to about 15 tokens.

    total = fit * place                for a fitting candidate
          = -misfit_penalty            for a candidate the judge rated below fit.misfit_below
          = 0                          for "geen"
          = -unparsed_penalty          for anything else

- fit: the judged fit (fit table), with `relative: true` divided by the best judged fit among this
  text's candidates and then scaled with low/high. With the absolute scale every judge score of 4
  or more became 1.0, so two or three candidates often tied and GRPO had nothing to learn from.
- place (`place.method`):
  - `none`: every place counts 1.0; only the proverb is learned.
  - `rule`: no judge. The last sentence is the moral when its similarity to the proverb's meaning is
    at least `moral_similarity` and (with `require_most_similar`) no other sentence is closer.
    `embedder`: `reward` (config["embedder"]) or `retrieval` (the e5 search model); calibrate with
    run.py moral-sheet / moral-check. The place
    value then comes from `if_moral`, otherwise from `otherwise`. Not calibrated against people.
  - `table`: the v9 place table (run.py judge-place), relative to the best allowed place.

Other text (v9 generations, the table baseline of v9) is read with insertion.parse as a fallback, so
old generations can be scored with this reward; a place outside `slots` is named "other".
"""
from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import mean
from typing import Any

SLOT_WORDS = {
    "start": "vooraan",
    "before_last": "voor de laatste zin",
    "end": "achteraan",
    "replace_last": "vervang de laatste zin",
}
_SLOT_ALIASES = {
    "vooraan": "start",
    "voor de laatste zin": "before_last",
    "achteraan": "end",
    "vervang de laatste zin": "replace_last",
    "in plaats van de laatste zin": "replace_last",
}
CHOICE_KEYS = frozenset({"mode", "fit", "place", "misfit_penalty", "unparsed_penalty", "slots"})
FIT_KEYS = frozenset({"method", "low", "high", "relative", "misfit_below"})
PLACE_METHODS = ("none", "rule", "table")


@dataclass(frozen=True)
class PlaceRule:
    moral_similarity: float = 0.5
    embedder: str = "reward"  # reward: config["embedder"]; retrieval: the e5 search model (moral.py)
    require_most_similar: bool = True
    embedder_device: str | None = None  # None: the embedder's own setting; "cpu" saves GPU memory
    if_moral: Mapping[str, float] = field(default_factory=dict)
    otherwise: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ChoiceSettings:
    fit: Any  # reward.FitSettings, method table
    fit_relative: bool = True
    misfit_below: float = 0.5
    misfit_penalty: float = 0.2
    unparsed_penalty: float = 1.0
    slots: tuple[str, ...] = ("start", "before_last", "end", "replace_last")
    place_method: str = "rule"
    rule: PlaceRule = field(default_factory=PlaceRule)
    place_scale: Any = None  # reward.ScaleSettings, method table
    mode: str = "choice"
    needs_nli: bool = field(default=False, init=False)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ChoiceSettings":
        from spreekwoord.reward import FitSettings, ScaleSettings

        unknown = sorted(set(config) - CHOICE_KEYS)
        if unknown:
            raise ValueError(f"reward (mode choice) has unknown keys {unknown}")
        fit_config = dict(config["fit"])
        unknown = sorted(set(fit_config) - FIT_KEYS)
        if unknown:
            raise ValueError(f"reward.fit (mode choice) has unknown keys {unknown}")
        fit = FitSettings(method=fit_config.get("method", "table"), low=fit_config["low"], high=fit_config["high"])
        if fit.method != "table":
            raise ValueError("reward mode choice needs fit.method 'table'")
        slots = tuple(config.get("slots") or SLOT_WORDS)
        bad = sorted(set(slots) - set(SLOT_WORDS))
        if bad or len(set(slots)) != len(slots):
            raise ValueError(f"reward.slots must be distinct names from {sorted(SLOT_WORDS)}, got {list(slots)}")
        place = dict(config.get("place") or {"method": "none"})
        method = place.pop("method", "none")
        if method not in PLACE_METHODS:
            raise ValueError(f"reward.place.method must be one of {PLACE_METHODS}, got {method!r}")
        rule, scale = PlaceRule(), None
        if method == "rule":
            unknown = sorted(set(place) - {"moral_similarity", "embedder", "require_most_similar", "embedder_device", "if_moral", "otherwise"})
            if unknown:
                raise ValueError(f"reward.place (rule) has unknown keys {unknown}")
            for profile in ("if_moral", "otherwise"):
                names = set(place.get(profile) or {}) - {*SLOT_WORDS, "other"}
                if names:
                    raise ValueError(f"reward.place.{profile} has unknown places {sorted(names)}")
            rule = PlaceRule(
                moral_similarity=float(place.get("moral_similarity", 0.5)),
                embedder=str(place.get("embedder", "reward")),
                require_most_similar=bool(place.get("require_most_similar", True)),
                embedder_device=place.get("embedder_device"),
                if_moral={k: float(v) for k, v in (place.get("if_moral") or {}).items()},
                otherwise={k: float(v) for k, v in (place.get("otherwise") or {}).items()},
            )
        elif method == "table":
            unknown = sorted(set(place) - {"low", "high"})
            if unknown:
                raise ValueError(f"reward.place (table) has unknown keys {unknown}")
            scale = ScaleSettings(low=float(place.get("low", 0.6)), high=float(place.get("high", 1.0)))
        elif place:
            raise ValueError(f"reward.place (none) takes no other keys, got {sorted(place)}")
        return cls(
            fit=fit,
            fit_relative=bool(fit_config.get("relative", True)),
            misfit_below=float(fit_config.get("misfit_below", 0.5)),
            misfit_penalty=float(config.get("misfit_penalty", 0.2)),
            unparsed_penalty=float(config.get("unparsed_penalty", 1.0)),
            slots=slots,
            place_method=method,
            rule=rule,
            place_scale=scale,
        )


# --- places -----------------------------------------------------------------------------------------


def insertion_slot(name: str, n_sentences: int) -> str:
    """The insertion.render slot for a place name, in a text of n sentences."""
    n = n_sentences
    if name == "start":
        return "ins0"
    if name == "before_last":
        return f"ins{max(n - 1, 0)}"
    if name == "end":
        return f"ins{n}"
    if name == "replace_last":
        if n == 0:
            raise ValueError("an empty text has no last sentence to replace")
        return f"rep{n - 1}"
    raise ValueError(f"unknown place {name!r}")


def slot_name(slot: str, n_sentences: int) -> str:
    """The place name of an insertion slot; "other" for a place the choice task does not offer."""
    kind, index, n = slot[:3], int(slot[3:]), n_sentences
    if kind == "rep":
        return "replace_last" if index == n - 1 else "other"
    if index == 0:
        return "start"
    if index == n:
        return "end"
    return "before_last" if index == n - 1 else "other"


def format_answer(index: int | None, slot: str | None = None) -> str:
    """The answer for candidate number `index` (1-based) at place `slot`; None: "geen"."""
    if index is None:
        return "Spreekwoord: geen"
    return f"Spreekwoord: {index}\nPlek: {SLOT_WORDS[slot]}"


# --- reading an answer ------------------------------------------------------------------------------


_NUMBER = re.compile(r"^spreekwoord\s*:\s*(\d+|geen)\s*[.!]?$")
_PLACE = re.compile(r"^plek\s*:\s*(.+?)\s*[.!]?$")


def _lines(text: str) -> list[str]:
    return [" ".join(line.replace("*", "").split()).lower() for line in text.splitlines() if line.strip()]


def parse_answer(text: str, n_candidates: int, slots: Sequence[str]) -> dict[str, Any]:
    """{"kind": "choice", "index", "slot"} | {"kind": "none"} | {"kind": "unparsed", "problem"}."""
    lines = _lines(text)
    if not lines:
        return {"kind": "unparsed", "problem": "leeg antwoord"}
    number = _NUMBER.match(lines[0])
    if number is None:
        return {"kind": "unparsed", "problem": "eerste regel is geen 'Spreekwoord: <nummer>'"}
    if number.group(1) == "geen":
        if len(lines) != 1:
            return {"kind": "unparsed", "problem": "na 'Spreekwoord: geen' hoort niets meer"}
        return {"kind": "none"}
    index = int(number.group(1))
    if not 1 <= index <= n_candidates:
        return {"kind": "unparsed", "problem": f"nummer {index} staat niet in de lijst van {n_candidates}"}
    if len(lines) != 2:
        return {"kind": "unparsed", "problem": "verwacht precies twee regels"}
    place = _PLACE.match(lines[1])
    name = _SLOT_ALIASES.get(place.group(1)) if place else None
    if name is None or name not in slots:
        return {"kind": "unparsed", "problem": "tweede regel is geen 'Plek: <plek uit de lijst>'"}
    return {"kind": "choice", "index": index, "slot": name}


def read_answer(
    text: str,
    source: str,
    candidate_ids: Sequence[str],
    settings: ChoiceSettings,
    ignored_ids: Collection[str] = (),
    *,
    allow_text: bool = False,
) -> dict[str, Any]:
    """parse_answer; with allow_text, full text (v9 generations and baselines, which have no
    answer field) as a fallback: a valid v9 insertion of one proverb is read as kind "text" with its
    proverb_id and place name. Training never allows text, so writing out the text (or copying the
    source to get the 0 of "geen") is not a way around the short answer."""
    from spreekwoord.insertion import InsertSettings, parse, sentences

    answer = parse_answer(text, len(candidate_ids), settings.slots)
    if answer["kind"] == "choice":
        answer["proverb_id"] = candidate_ids[answer["index"] - 1]
        return answer
    if answer["kind"] == "none" or not allow_text:
        return answer
    if " ".join(text.split()) == " ".join(source.split()):
        return {"kind": "none", "from_text": True}
    insert = InsertSettings(fit=settings.fit, place=None, allow_replace=True)
    parsed = parse(text, source, insert, ignored_ids, candidate_ids)
    events = parsed["events"]
    if not parsed["valid"] or len(events) != 1:
        problem = "; ".join(parsed["problems"]) or f"{len(events)} spreekwoorden ingevoegd"
        return {"kind": "unparsed", "problem": f"tekst: {problem}"}
    event = events[0]
    pid = event["proverb_id"]
    return {
        "kind": "text",
        "proverb_id": pid,
        "index": candidate_ids.index(pid) + 1 if pid in candidate_ids else None,
        "slot": slot_name(event["slot"], len(sentences(source))),
        "raw_slot": event["slot"],
    }


def render_answer(
    answer_text: str,
    source: str,
    candidate_ids: Sequence[str],
    form_of: Mapping[str, str] | Any,
    settings: ChoiceSettings,
) -> str:
    """The text the answer stands for: the source with the proverb at its place, or the source
    unchanged for "geen" and for an answer that cannot be read. form_of: proverb_id -> display form."""
    from spreekwoord.insertion import render, sentences

    answer = parse_answer(answer_text, len(candidate_ids), settings.slots)
    if answer["kind"] != "choice":
        return source
    pid = candidate_ids[answer["index"] - 1]
    return render(source, form_of[pid], insertion_slot(answer["slot"], len(sentences(source))))


# --- the reward -------------------------------------------------------------------------------------


def moral_check(source: str, paraphrase: str, embedder: Any, threshold: float,
                require_most_similar: bool = True) -> dict[str, Any]:
    """Is the last sentence the moral for this proverb: the sentence closest to its meaning, at
    least `threshold` similar? Vectors are unit length (semantic.py), so the dot product is cosine."""
    import numpy as np

    from spreekwoord.insertion import sentences

    parts = sentences(source)
    if not parts or embedder is None:
        return {"is_moral": False, "similarity": None, "last_is_most_similar": None}
    vectors = np.asarray(embedder.encode([paraphrase, *parts]), dtype=float)
    similarities = vectors[1:] @ vectors[0]
    last = float(similarities[-1])
    most = int(np.argmax(similarities)) == len(parts) - 1
    return {"is_moral": bool((most or not require_most_similar) and last >= threshold), "similarity": last,
            "last_is_most_similar": most}


def moral_summary(checks: Sequence[Mapping[str, Any]], thresholds=(0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.825, 0.85, 0.875, 0.9)) -> dict:
    """How the moral rule would decide at other thresholds, to pick moral_similarity on dev."""
    import numpy as np

    checks = [c for c in checks if c["similarity"] is not None]
    if not checks:
        return {}
    sims = np.array([c["similarity"] for c in checks])
    most = np.array([bool(c["last_is_most_similar"]) for c in checks])
    return {
        "n": len(checks),
        "last_is_most_similar": float(most.mean()),
        "similarity_quantiles": {q: round(float(np.quantile(sims, q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "share_moral_at": {t: float((most & (sims >= t)).mean()) for t in thresholds},
    }


def _best_judged_fit(source: str, candidate_ids: Sequence[str], fit_table) -> float | None:
    judged = [fit_table.get(source, pid) for pid in candidate_ids] if fit_table is not None else []
    judged = [j for j in judged if j is not None]
    return max(judged) if judged else None


def credit(
    source: str,
    proverb_id: str,
    name: str,
    candidate_ids: Sequence[str],
    settings: ChoiceSettings,
    *,
    fit_table,
    place_table=None,
    paraphrases: Mapping[str, str] | None = None,
    embedder: Any = None,
    raw_slot: str | None = None,
) -> dict[str, Any]:
    """Fit, place and total for one proverb at one place."""
    from spreekwoord.insertion import sentences

    judged = fit_table.get(source, proverb_id) if fit_table is not None else None
    misfit = judged is None or judged < settings.misfit_below
    best = _best_judged_fit(source, candidate_ids, fit_table)
    if misfit:
        fit = 0.0
    elif settings.fit_relative:
        fit = settings.fit.apply(judged / best) if best else 0.0
    else:
        fit = settings.fit.apply(judged)

    moral: dict[str, Any] = {"is_moral": None, "similarity": None}
    if settings.place_method == "none":
        place = 1.0
    elif settings.place_method == "rule":
        if paraphrases is None:
            raise ValueError("place.method 'rule' needs the paraphrases and the reward embedder")
        moral = moral_check(source, paraphrases[proverb_id], embedder, settings.rule.moral_similarity,
                            settings.rule.require_most_similar)
        profile = settings.rule.if_moral if moral["is_moral"] else settings.rule.otherwise
        place = float(profile.get(name, 0.0))
    else:  # table, relative to the best place this task offers
        n = len(sentences(source))
        slot = raw_slot or (insertion_slot(name, n) if name != "other" else None)
        judged_place = place_table.get(source, proverb_id, slot) if slot else None
        offered = [place_table.get(source, proverb_id, insertion_slot(s, n)) for s in settings.slots]
        best_place = max((p for p in offered if p is not None), default=None)
        place = settings.place_scale.apply(judged_place / best_place) if judged_place and best_place else 0.0
    total = -settings.misfit_penalty if misfit else fit * place
    return {"fit": fit, "place": place, "total": total, "misfit": misfit, "judged_fit": judged,
            "is_moral": moral["is_moral"], "moral_similarity": moral["similarity"]}


def best_choice(
    source: str,
    candidate_ids: Sequence[str],
    settings: ChoiceSettings,
    *,
    fit_table,
    place_table=None,
    paraphrases: Mapping[str, str] | None = None,
    embedder: Any = None,
) -> dict[str, Any] | None:
    """The (candidate, place) with the highest total, or None when nothing is above 0 ("geen").
    Ties: the higher unscaled judged fit, then the earlier place in `slots`."""
    best, best_key = None, None
    for index, pid in enumerate(candidate_ids, start=1):
        for order, name in enumerate(settings.slots):
            c = credit(source, pid, name, candidate_ids, settings, fit_table=fit_table, place_table=place_table,
                       paraphrases=paraphrases, embedder=embedder)
            if c["total"] <= 0:
                continue
            key = (c["total"], c["judged_fit"] or 0.0, -order)
            if best_key is None or key > best_key:
                best, best_key = {"index": index, "proverb_id": pid, "slot": name, **c}, key
    return best


def score_choice(
    completion: str,
    *,
    source_text: str,
    candidate_ids: Sequence[str],
    source_proverb_ids: Sequence[str] = (),
    settings: ChoiceSettings,
    paraphrases: Mapping[str, str] | None = None,
    embedder: Any = None,
    ignored_ids: Collection[str] = frozenset(),
    fit_table: Any = None,
    place_table: Any = None,
    allow_text: bool = False,
) -> dict[str, Any]:
    """Same keys as reward.score_completion and insertion.score_insert, so training logs and
    evaluation reports keep working: faithfulness = meaning = coverage = the answer could be read,
    integration = place, proverbs = total of a read answer."""
    from spreekwoord.insertion import sentences

    candidate_ids = list(candidate_ids)
    answer = read_answer(completion, source_text, candidate_ids, settings, ignored_ids, allow_text=allow_text)
    best = best_choice(source_text, candidate_ids, settings, fit_table=fit_table, place_table=place_table,
                       paraphrases=paraphrases, embedder=embedder)
    best_fit_id = None
    if fit_table is not None and candidate_ids:
        judged = {pid: fit_table.get(source_text, pid) for pid in candidate_ids}
        known = {pid: j for pid, j in judged.items() if j is not None}
        best_fit_id = max(known, key=known.get) if known else None

    parsed = answer["kind"] != "unparsed"
    chosen = answer.get("proverb_id")
    c = None
    if chosen is not None:
        c = credit(source_text, chosen, answer["slot"], candidate_ids, settings, fit_table=fit_table,
                   place_table=place_table, paraphrases=paraphrases, embedder=embedder, raw_slot=answer.get("raw_slot"))
    if not parsed:
        total = -settings.unparsed_penalty
    elif c is None:
        total = 0.0
    else:
        total = c["total"]

    n = len(sentences(source_text))
    slot = None
    if chosen is not None:
        slot = answer.get("raw_slot") or insertion_slot(answer["slot"], n)
    new_ids = [chosen] if chosen is not None else []
    choice_detail = {
        "kind": answer["kind"],
        "problem": answer.get("problem"),
        "index": answer.get("index"),
        "slot_name": answer.get("slot"),
        "misfit": None if c is None else c["misfit"],
        "is_moral": None if c is None else c["is_moral"],
        "moral_similarity": None if c is None else c["moral_similarity"],
        "best": None if best is None else {k: best[k] for k in ("index", "proverb_id", "slot", "total")},
        "best_fit_id": best_fit_id,
        "picked_best_fit": None if chosen is None or best_fit_id is None else chosen == best_fit_id,
        "matches_best": (best is None and answer["kind"] == "none")
        or (best is not None and chosen == best["proverb_id"] and answer.get("slot") == best["slot"]),
    }
    detail = {
        "new_ids": new_ids,
        "candidate_hits": sum(pid in set(candidate_ids) for pid in new_ids),
        "allowed": 1,
        "excess": 0,
        "repeats": 0,
        "fit_by_id": {chosen: c["fit"]} if c else {},
        "recall": None,
        "precision": None,
        "valid": parsed,
        "problems": [answer["problem"]] if answer.get("problem") else [],
        "slots": {chosen: slot} if chosen is not None else {},
        "place_by_id": {chosen: c["place"]} if c else {},
        "missing_place": [],
        "placement": {chosen: slot} if chosen is not None else {},
        "replaced_sentences": {chosen: int(slot[3:])} if slot and slot.startswith("rep") else {},
        "form_flags": {},
        "dumped_ids": [],
        "choice": choice_detail,
    }
    return {
        "proverbs": float(total) if parsed else 0.0,
        "meaning": 1.0 if parsed else 0.0,
        "fit": c["fit"] if c else 0.0,
        "integration": c["place"] if c else 0.0,
        "length": 0.0,
        "coverage": 1.0 if parsed else 0.0,
        "dumped": 0.0,
        "faithfulness": 1.0 if parsed else 0.0,
        "form": 0.0,
        "total": float(total),
        "detail": detail,
        "matches": [{"proverb_id": chosen, "slot": slot, "matched_text": None}] if chosen is not None else [],
    }


def choice_metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Shares to log during training: how often the policy says "geen", writes something unreadable,
    picks the best-fitting candidate, picks number 1 (position bias) and matches the best choice."""
    details = [r["detail"]["choice"] for r in results if "choice" in r["detail"]]
    if not details:
        return {}
    picked = [d for d in details if d["index"] is not None]
    metrics = {
        "choice/none": mean(d["kind"] == "none" for d in details),
        "choice/unparsed": mean(d["kind"] == "unparsed" for d in details),
        "choice/matches_best": mean(bool(d["matches_best"]) for d in details),
    }
    if picked:
        metrics["choice/first_candidate"] = mean(d["index"] == 1 for d in picked)
        known = [d for d in picked if d["picked_best_fit"] is not None]
        if known:
            metrics["choice/best_fit"] = mean(bool(d["picked_best_fit"]) for d in known)
        metrics["choice/misfit"] = mean(bool(d["misfit"]) for d in picked)
    return metrics


# --- baselines and SFT targets ----------------------------------------------------------------------


def _resources(config: Mapping[str, Any]):
    from spreekwoord.reward import build_resources

    return build_resources(config)


BASELINE_POLICIES = ("best", "first", "random", "random-end", "best-end")


def baseline_answer(example: Mapping[str, Any], policy: str, settings: ChoiceSettings, resources) -> str:
    """Answers without a model, to read the trained model's numbers against:
    - `best`: the best choice from the tables (the upper bound for this reward);
    - `first`: candidate 1 at the first place in `slots` (what position alone is worth);
    - `random`: a random candidate at a random place (what chance is worth);
    - `random-end`: a random candidate, always achteraan (the safe place, no proverb choice);
    - `best-end`: the candidate with the highest judged fit, always achteraan (proverb choice
      without place choice).
    Random choices are seeded with the text_id, so every run gives the same file."""
    import random

    candidate_ids = list(example["candidate_ids"])
    if not candidate_ids:
        return format_answer(None)
    rng = random.Random(f"baseline:{example['text_id']}")
    if policy == "first":
        return format_answer(1, settings.slots[0])
    if policy == "random":
        return format_answer(rng.randint(1, len(candidate_ids)), rng.choice(settings.slots))
    if policy == "random-end":
        return format_answer(rng.randint(1, len(candidate_ids)), "end")
    if policy == "best-end":
        judged = [resources.fit_table.get(example["source_text"], pid) or 0.0 for pid in candidate_ids]
        return format_answer(judged.index(max(judged)) + 1, "end")
    best = best_choice(example["source_text"], candidate_ids, settings, fit_table=resources.fit_table,
                       place_table=resources.place_table, paraphrases=resources.paraphrases,
                       embedder=resources.embedder)
    return format_answer(None) if best is None else format_answer(best["index"], best["slot"])


def choice_baseline(config: Mapping[str, Any], split: str, *, policy: str = "best", final: bool = False):
    """Write <run_dir>/generations-<table|first>/<split>.jsonl with an answer per text, scored later by
    `run.py evaluate` like any generations file. No model is trained or loaded."""
    import json
    from collections import Counter

    from spreekwoord.config import config_hash
    from spreekwoord.lexicon_filter import display_form
    from spreekwoord.runmeta import run_metadata, write_meta
    from spreekwoord.training import build_dataset, run_dir_for

    if split == "test" and not final:
        raise PermissionError("the test split needs final=True (--final); tune on dev")
    if policy not in BASELINE_POLICIES:
        raise ValueError(f"policy must be one of {BASELINE_POLICIES}, got {policy!r}")
    settings = ChoiceSettings.from_config(config["reward"])
    resources = _resources(config)
    forms = {pid: display_form(e["canonical_form"]) for pid, e in resources.entries.items()}
    tag = "table" if policy == "best" else policy
    output = run_dir_for(dict(config)) / f"generations-{tag}" / f"{split}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, places, morals, best_checks = [], Counter(), [], []
    for example in build_dataset(dict(config), split):
        answer = baseline_answer(example, policy, settings, resources)
        source, candidate_ids = example["source_text"], list(example["candidate_ids"])
        parsed = parse_answer(answer, len(candidate_ids), settings.slots)
        places[parsed.get("slot", "geen")] += 1
        if settings.place_method == "rule":
            checks = {pid: moral_check(source, resources.paraphrases[pid], resources.embedder,
                                       settings.rule.moral_similarity, settings.rule.require_most_similar)
                      for pid in candidate_ids}
            morals += [c["is_moral"] for c in checks.values()]
            judged = {pid: resources.fit_table.get(source, pid) for pid in candidate_ids}
            judged = {pid: j for pid, j in judged.items() if j is not None}
            if judged:  # the candidate the judge rates best: the one the policy should pick
                best_checks.append(checks[max(judged, key=judged.get)])
        rows.append({
            "text_id": example["text_id"],
            "source_text": source,
            "candidate_ids": candidate_ids,
            "source_proverb_ids": list(example["source_proverb_ids"]),
            "candidates": [{"proverb_id": p, "form": forms[p]} for p in candidate_ids],
            "answer": answer,
            "completion": render_answer(answer, source, candidate_ids, forms, settings),
        })
    output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = {"places": dict(places.most_common()),
               "share_moral_pairs": mean(morals) if morals else None,
               "moral_best_candidate": moral_summary(best_checks)}
    write_meta(output, run_metadata(dict(config), step=f"choice-baseline-{policy}", config_hash=config_hash(dict(config)),
                                    split=split, final=final, n_rows=len(rows), summary=summary))
    print(f"plekken: {summary['places']}")
    if morals:
        print(f"laatste zin herkend als moraal in {summary['share_moral_pairs']:.0%} van de (tekst, kandidaat)-paren"
              f" (place.moral_similarity {settings.rule.moral_similarity})")
        m = summary["moral_best_candidate"]
        if m:
            print(f"best passende kandidaat ({m['n']} teksten): laatste zin is de meest gelijkende zin in"
                  f" {m['last_is_most_similar']:.0%}; gelijkenis met de laatste zin, kwantielen {m['similarity_quantiles']}")
            print("aandeel moraal per drempel: " + ", ".join(f"{t}: {v:.0%}" for t, v in m["share_moral_at"].items()))
    return output


def sft_rows(config: Mapping[str, Any], *, limit: int | None = None, stats: dict | None = None) -> list[dict]:
    """Prompt-completion rows for the SFT warm-up: per train text the best choice from the tables.
    The targets come from the fit judge's table and the place setting, never from dev or test."""
    from collections import Counter

    from spreekwoord.training import build_dataset

    settings = ChoiceSettings.from_config(config["reward"])
    resources = _resources(config)
    counts: Counter = Counter()
    data_stats: dict = {}
    rows = []
    for example in build_dataset(dict(config), "train", limit=limit, stats=data_stats, part="sft"):
        answer = baseline_answer(example, "best", settings, resources)
        parsed = parse_answer(answer, len(example["candidate_ids"]), settings.slots)
        counts[parsed.get("slot", "geen")] += 1
        if parsed.get("index"):
            counts[f"nummer {parsed['index']}"] += 1
        rows.append({"prompt": example["prompt"], "completion": [{"role": "assistant", "content": answer}]})
    if stats is not None:
        stats.update(data_stats)
        stats["targets"] = dict(counts.most_common())
    return rows
