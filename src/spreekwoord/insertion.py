"""Reward v9 (`reward.mode: insert`): the source text stays word for word, and each proverb is a
sentence of its own, at the best place in the text.

A proverb is a sentence by itself, so it is not worked into another sentence. The policy only chooses
which candidate proverb, and where: before sentence i (`ins<i>`, i = 0..n, `ins<n>` is at the end) or,
with `allow_replace`, in place of sentence i (`rep<i>`). Most texts end with a literal moral that says
what the proverb says; replacing it avoids saying the same thing twice.

    total = sum over added proverbs (best first) of decay**k * fit * place        if the gate holds
          = -invalid_penalty * (1 - 0.5 * kept_share)                             otherwise
          = -empty_penalty                                                        for an empty answer

- gate: every source sentence is still there, unchanged (case, spaces and punctuation aside) and in
  order, and every other sentence is exactly one lexicon proverb with at most `max_extra_words`
  words around it. kept_share is the share of source sentences kept unchanged, so a near copy is
  punished less than a free rewrite and the policy can climb towards the gate.
- fit: the judged fit of the proverb for the source (fit table, as in v8).
- place: the judged quality of that place for that proverb (place table, `run.py judge-place`).
  A place missing from the table counts as 0.

Runs v8-final and v8.6 found shortcuts in a reward that measured how much a rewrite changed (proverbs
appended after a copy, glued on with a comma, filler sentences). Here nothing can change except the
inserted sentences, so those shortcuts do not exist; what is left to learn is the choice.
"""
from __future__ import annotations

import difflib
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import mean
from typing import Any

INSERT_KEYS = frozenset(
    {"mode", "fit", "place", "invalid_penalty", "empty_penalty", "max_proverbs", "decay", "excess_penalty",
     "allow_replace", "max_extra_words"}
)


@dataclass(frozen=True)
class InsertSettings:
    fit: Any  # reward.FitSettings, method table
    place: Any  # reward.ScaleSettings on the place score in 0..1
    invalid_penalty: float = 0.5
    empty_penalty: float = 1.0
    max_proverbs: int = 1
    decay: float = 0.5
    excess_penalty: float = 1.0  # per valid proverb sentence beyond max_proverbs
    allow_replace: bool | str = True  # True: any sentence, "last": only the last one, False: none
    max_extra_words: int = 0  # words allowed next to the proverb in its sentence ("Zoals men zegt: ...")
    place_relative: bool = False  # place = judged place / best judged place of this proverb in this text
    mode: str = "insert"
    needs_nli: bool = field(default=False, init=False)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "InsertSettings":
        from spreekwoord.reward import FitSettings, ScaleSettings

        unknown = sorted(set(config) - INSERT_KEYS)
        if unknown:
            raise ValueError(f"reward (mode insert) has unknown keys {unknown}")
        fit = FitSettings(**config["fit"])
        if fit.method != "table":
            raise ValueError("reward mode insert needs fit.method 'table'")
        return cls(
            fit=fit,
            place=ScaleSettings(**{k: v for k, v in config["place"].items() if k not in ("relative", "method")}),
            place_relative=bool(config["place"].get("relative", False)),
            invalid_penalty=float(config.get("invalid_penalty", 0.5)),
            empty_penalty=float(config.get("empty_penalty", 1.0)),
            max_proverbs=int(config.get("max_proverbs", 1)),
            decay=float(config.get("decay", 0.5)),
            excess_penalty=float(config.get("excess_penalty", 1.0)),
            allow_replace=_allow_replace(config.get("allow_replace", True)),
            max_extra_words=int(config.get("max_extra_words", 0)),
        )


def _allow_replace(value: Any) -> bool | str:
    if value in (True, False, "last"):
        return value
    raise ValueError(f"reward.allow_replace must be true, false or 'last', got {value!r}")


def replaceable(n: int, allow_replace: bool | str) -> list[int]:
    """Indexes of the sentences a proverb may replace in a text of n sentences."""
    if allow_replace == "last":
        return [n - 1] if n else []
    return list(range(n)) if allow_replace else []


# --- sentences and slots --------------------------------------------------------------------------


_END = re.compile(r"[.!?…]+[\"'”’»]*(?=\s|$)")  # closing quotes stay with their sentence: 'Blorp.' Het


def sentences(text: str) -> list[str]:
    parts, start = [], 0
    for match in _END.finditer(text):
        parts.append(text[start : match.end()].strip())
        start = match.end()
    parts.append(text[start:].strip())
    return [p for p in parts if p]


def _norm(sentence: str) -> str:
    from spreekwoord.reward import _plain

    return _plain(sentence)


def slots(source: str, allow_replace: bool | str = True) -> list[str]:
    n = len(sentences(source))
    return [f"ins{i}" for i in range(n + 1)] + [f"rep{i}" for i in replaceable(n, allow_replace)]


def proverb_sentence(form: str) -> str:
    form = form.strip().rstrip(".!?…")
    return (form[:1].upper() + form[1:] + ".") if form else form


def render(source: str, form: str, slot: str) -> str:
    """The source with the proverb as a sentence of its own at `slot`."""
    parts = sentences(source)
    kind, index = slot[:3], int(slot[3:])
    if not 0 <= index <= len(parts) - (kind == "rep"):
        raise ValueError(f"slot {slot} does not exist for a text of {len(parts)} sentences")
    line = proverb_sentence(form)
    if kind == "ins":
        parts = parts[:index] + [line] + parts[index:]
    elif kind == "rep":
        parts = parts[:index] + [line] + parts[index + 1 :]
    else:
        raise ValueError(f"unknown slot {slot!r}")
    return " ".join(parts)


def describe_slot(source: str, slot: str) -> str:
    parts = sentences(source)
    kind, index = slot[:3], int(slot[3:])
    if kind == "rep":
        return f'in de plaats van de zin "{parts[index]}"'
    if index == 0:
        return "vooraan, voor de eerste zin"
    if index == len(parts):
        return "achteraan, na de laatste zin"
    return f"tussen zin {index} en zin {index + 1}"


# --- parsing a completion -------------------------------------------------------------------------


def lone_proverb(sentence: str, ignored: Collection[str], max_extra_words: int, candidate_ids=()) -> dict | None:
    """The match when the sentence is exactly one lexicon proverb (plus at most max_extra_words)."""
    from spreekwoord.reward import _matches, _words, replace_spans, resolve_overlaps

    found = resolve_overlaps([m for m in _matches(sentence) if m["proverb_id"] not in ignored], candidate_ids)
    if len({m["proverb_id"] for m in found}) != 1:
        return None
    rest = _words(replace_spans(sentence, [(m["span"], " ") for m in found]))
    return dict(found[0]) if len(rest) <= max_extra_words else None


def parse(
    completion: str,
    source: str,
    settings: InsertSettings,
    ignored: Collection[str] = (),
    candidate_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Align completion sentences to source sentences. Returns valid, kept_share, the inserted
    proverbs as events (proverb_id, slot, matched_text) and the reasons the gate failed."""
    src, out = sentences(source), sentences(completion)
    ns, no = [_norm(s) for s in src], [_norm(s) for s in out]
    events, problems, kept = [], [], 0

    def proverb_at(j: int, slot: str) -> None:
        match = lone_proverb(out[j], ignored, settings.max_extra_words, candidate_ids)
        if match is None:
            problems.append(f"zin {j + 1} is geen bronzin en geen los spreekwoord: {out[j]!r}")
        else:
            events.append({"proverb_id": match["proverb_id"], "slot": slot, "matched_text": match["matched_text"]})

    matcher = difflib.SequenceMatcher(None, ns, no, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            kept += i2 - i1
        elif op == "insert":
            for j in range(j1, j2):
                proverb_at(j, f"ins{i1}")
        elif op == "delete":
            problems.append(f"bronzin(nen) {i1 + 1}-{i2} weggelaten")
        else:  # replace
            n_src, n_out = i2 - i1, j2 - j1
            lone = [lone_proverb(out[j], ignored, settings.max_extra_words, candidate_ids) for j in range(j1, j2)]
            allowed = set(replaceable(len(src), settings.allow_replace))
            if all(i in allowed for i in range(i1, i2)) and n_out >= n_src and all(lone):
                for k in range(n_out):
                    proverb_at(j1 + k, f"rep{i1 + k}" if k < n_src else f"ins{i2}")
            else:
                problems.append(f"bronzin(nen) {i1 + 1}-{i2} gewijzigd")
                # Unchanged-but-moved or proverb sentences inside a changed block still say nothing
                # about the gate; only exact source sentences count as kept.
    return {
        "valid": not problems and bool(out),
        "kept_share": kept / len(src) if src else 1.0,
        "events": events,
        "problems": problems,
    }


# --- the place table ------------------------------------------------------------------------------


def place_key(source: str, proverb_id: str, slot: str) -> str:
    from spreekwoord.judge import text_hash

    return f"{text_hash(source)}:{proverb_id}:{slot}"


class PlaceTable:
    """(source, proverb_id, slot) -> place quality in 0..1, from `run.py judge-place`: the 1-5 score
    mapped to 0..1 (method score), or the probability that the judge picks this place (method rank)."""

    def __init__(self, rows=()) -> None:
        from spreekwoord.judge import score_to_fit

        self._place = {row["key"]: row["prob"] if "prob" in row else score_to_fit(row["score"]) for row in rows}
        self._best: dict[str, float] = {}  # text_hash:proverb_id -> best place over all slots
        for key, value in self._place.items():
            pair = key.rsplit(":", 1)[0]
            self._best[pair] = max(value, self._best.get(pair, 0.0))

    def best(self, source: str, proverb_id: str) -> float | None:
        return self._best.get(place_key(source, proverb_id, "x").rsplit(":", 1)[0])

    @classmethod
    def load(cls, path) -> "PlaceTable":
        import json
        from pathlib import Path

        if not Path(path).exists():
            raise FileNotFoundError(f"{path} is missing; run `run.py judge-place` first")
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return cls(json.loads(line) for line in lines if line.strip())

    def get(self, source: str, proverb_id: str, slot: str) -> float | None:
        return self._place.get(place_key(source, proverb_id, slot))

    def __len__(self) -> int:
        return len(self._place)


# --- the reward -----------------------------------------------------------------------------------


def credit(source: str, proverb_id: str, slot: str, settings: InsertSettings, fit_table, place_table) -> dict:
    judged_fit = fit_table.get(source, proverb_id) if fit_table is not None else None
    judged_place = place_table.get(source, proverb_id, slot) if place_table is not None else None
    fit = 0.0 if judged_fit is None else settings.fit.apply(judged_fit)
    if judged_place is None:
        place = 0.0
    elif settings.place_relative:
        best = place_table.best(source, proverb_id) or 0.0
        place = settings.place.apply(judged_place / best) if best > 0 else 0.0
    else:
        place = settings.place.apply(judged_place)
    return {
        "fit": fit,
        "place": place,
        "credit": fit * place,
        "missing_place": judged_place is None,
        "judged_fit": judged_fit,  # unscaled 0..1, to break ties where the scaled values saturate at 1
        "judged_place": judged_place,
    }


def score_insert(
    completion: str,
    *,
    source_text: str,
    candidate_ids: Sequence[str],
    source_proverb_ids: Sequence[str],
    settings: InsertSettings,
    ignored_ids: Collection[str] = frozenset(),
    fit_table: Any = None,
    place_table: Any = None,
) -> dict[str, Any]:
    """Same keys as reward.score_completion, so training logs and evaluation reports keep working:
    faithfulness = gate (1/0), coverage = kept_share, integration = mean place, fit = mean fit."""
    text = completion.strip()
    parsed = parse(text, source_text, settings, ignored_ids, candidate_ids) if text else {
        "valid": False, "kept_share": 0.0, "events": [], "problems": ["leeg antwoord"]}
    already = set(source_proverb_ids)
    candidates = set(candidate_ids)
    events = [e for e in parsed["events"] if e["proverb_id"] not in already]
    seen, scored_events, repeats = set(), [], 0
    for event in events:
        if event["proverb_id"] in seen:
            repeats += 1
            continue
        seen.add(event["proverb_id"])
        scored_events.append({**event, **credit(source_text, event["proverb_id"], event["slot"], settings, fit_table, place_table)})
    credits = sorted((e["credit"] for e in scored_events), reverse=True)
    excess = max(0, len(credits) - settings.max_proverbs) + repeats
    gain = sum(c * settings.decay**k for k, c in enumerate(credits[: settings.max_proverbs]))
    gain -= settings.excess_penalty * excess
    if not text:
        total = -settings.empty_penalty
    elif not parsed["valid"]:
        total = -settings.invalid_penalty * (1.0 - 0.5 * parsed["kept_share"])
    else:
        total = gain
    new_ids = [e["proverb_id"] for e in scored_events]
    fit_by_id = {e["proverb_id"]: e["fit"] for e in scored_events}
    detail = {
        "new_ids": new_ids,
        "candidate_hits": sum(pid in candidates for pid in new_ids),
        "allowed": settings.max_proverbs,
        "excess": excess,
        "repeats": repeats,
        "fit_by_id": fit_by_id,
        "recall": None,
        "precision": None,
        "valid": parsed["valid"],
        "problems": parsed["problems"],
        "slots": {e["proverb_id"]: e["slot"] for e in scored_events},
        "place_by_id": {e["proverb_id"]: e["place"] for e in scored_events},
        "missing_place": [e["proverb_id"] for e in scored_events if e["missing_place"]],
        "placement": {e["proverb_id"]: e["slot"] for e in scored_events},
        "replaced_sentences": {e["proverb_id"]: int(e["slot"][3:]) for e in scored_events if e["slot"].startswith("rep")},
        "form_flags": {},
        "dumped_ids": [],
    }
    return {
        "proverbs": float(gain),
        "meaning": 1.0 if parsed["valid"] else 0.0,
        "fit": mean(fit_by_id.values()) if fit_by_id else 0.0,
        "integration": mean(e["place"] for e in scored_events) if scored_events else 0.0,
        "length": 0.0 if text else -1.0,
        "coverage": float(parsed["kept_share"]),
        "dumped": 0.0,
        "faithfulness": 1.0 if parsed["valid"] else 0.0,
        "form": 0.0,
        "total": float(total),
        "detail": detail,
        "matches": [{"proverb_id": e["proverb_id"], "slot": e["slot"], "matched_text": e["matched_text"]} for e in scored_events],
    }


def best_choice(
    source: str,
    candidate_ids: Sequence[str],
    settings: InsertSettings,
    fit_table,
    place_table,
) -> dict[str, Any] | None:
    """The (proverb, slot) with the highest credit, or None when no credit is above 0: what the
    table baseline writes, and the upper bound for a policy limited to one proverb."""
    best, best_key = None, None
    for pid in candidate_ids:
        for slot in slots(source, settings.allow_replace):
            c = credit(source, pid, slot, settings, fit_table, place_table)
            if c["credit"] <= 0:
                continue
            # Scaled credit first; the unscaled judge values break ties (with high 0.75 every score
            # of 4 or more is 1.0, and the first slot, ins0, used to win every tie).
            key = (c["credit"], (c["judged_fit"] or 0.0) * (c["judged_place"] or 0.0))
            if best_key is None or key > best_key:
                best, best_key = {"proverb_id": pid, "slot": slot, **c}, key
    return best


# --- the table baseline ---------------------------------------------------------------------------


def table_baseline(config: Mapping[str, Any], split: str, *, final: bool = False):
    """Write <run_dir>/generations-table/<split>.jsonl: per text the best (candidate, slot) from the fit
    and place tables inserted into the source, or the source unchanged when no credit is above 0.
    No model is trained or loaded; `run.py evaluate` scores the file like any other generations."""
    import json

    from spreekwoord.config import config_hash
    from spreekwoord.judge import FitTable, place_table_path, table_path
    from spreekwoord.lexicon_filter import display_form
    from spreekwoord.data import read_lexicon
    from spreekwoord.runmeta import run_metadata, write_meta
    from spreekwoord.training import build_dataset, run_dir_for

    if split == "test" and not final:
        raise PermissionError("the test split needs final=True (--final); tune on dev")
    settings = InsertSettings.from_config(config["reward"])
    fit_table, place_table = FitTable.load(table_path(config)), PlaceTable.load(place_table_path(config))
    entries = {e["proverb_id"]: e for e in read_lexicon()}
    output = run_dir_for(dict(config)) / "generations-table" / f"{split}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, missing = [], 0
    for example in build_dataset(dict(config), split):
        source, candidate_ids = example["source_text"], list(example["candidate_ids"])
        missing += sum(place_table.get(source, pid, slot) is None for pid in candidate_ids
                       for slot in slots(source, settings.allow_replace))
        best = best_choice(source, candidate_ids, settings, fit_table, place_table)
        form = display_form(entries[best["proverb_id"]]["canonical_form"]) if best else None
        rows.append({
            "text_id": example["text_id"],
            "source_text": source,
            "candidate_ids": candidate_ids,
            "source_proverb_ids": list(example["source_proverb_ids"]),
            "candidates": [{"proverb_id": p, "form": display_form(entries[p]["canonical_form"])} for p in candidate_ids],
            "completion": render(source, form, best["slot"]) if best else source,
            "choice": best,
        })
    output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    write_meta(output, run_metadata(dict(config), step="table-baseline", config_hash=config_hash(dict(config)),
                                    split=split, final=final, n_rows=len(rows), missing_place=missing))
    if missing:
        print(f"LET OP: {missing} plaatsen ontbreken in de plaatstabel; draai judge-place --split {split}")
    return output
