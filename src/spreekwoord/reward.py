"""Reward for rewriting Dutch text with fitting proverbs while keeping its meaning.

    total = meaning * faithfulness * coverage * (base + proverbs_weight * integration * max(gain, 0))
            + proverbs_weight * min(gain, 0) + length_weight * length + form_weight * form

- meaning (0..1): embedding similarity between the source and the completion, with each added proverb
  replaced by its paraphrase. It multiplies the rest, so proverbs cannot buy back lost meaning.
- faithfulness (0..1, optional): sentence-level check with an NLI model. Recall: is every source
  sentence still entailed by the completion? Precision: is every new sentence entailed by the source?
  Run v7 dropped and invented sentences while the whole-text embedding stayed at 1.0 (89 of 100 dev
  texts); this catches both. 1.0 when `faithfulness` is not configured.
- gain: credit per added proverb, scaled by its fit, with diminishing returns, a density allowance and
  penalties for excess, repeats and proverbs copied as a list.
- fit (0..1): how well a proverb's paraphrase fits the source. `method: embedding` measures topic
  similarity, which run v7 showed rewards "Wie zijn neus schendt..." in any family text (Spearman 0.09
  with human fit). `method: nli` asks whether the source entails the paraphrase.
- coverage (0..1): how much of the source wording is still there, beyond a few words per proverb.
- integration (floor..1): `mode: removed_words` (runs up to v7) pays for source words a proverb
  replaced, which taught the model to delete sentences. `mode: placement` pays fully for a proverb in
  its own sentence or worked into a sentence, and `glued_credit` for one stuck with a comma or dash
  onto an otherwise unchanged source sentence.
- length (-1..0): penalty outside a length-ratio band; -1 for an empty completion.
- form (-1..0, optional): repeated sentences, repetition loops, "a/b" variants copied from the lexicon
  and a completion cut off mid-sentence.

Matches are cleaned before scoring: ids left out by `lexicon_filter` earn nothing, and where different
proverbs overlap (two lexicon rows with the same form, "Honger" inside "Honger is de beste kok") only
the longest counts.

Known limits: NLI and embeddings can miss negation and small word swaps, and the NLI model was not
trained on proverbs. Human validation (`run.py reward-check`, `validate-metric`) has to confirm that
the reward ranks rewrites the way people do.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from spreekwoord import matching
from spreekwoord.semantic import cosine

COMPONENTS = (
    "proverbs",
    "meaning",
    "fit",
    "integration",
    "coverage",
    "length",
    "dumped",
    "faithfulness",
    "form",
)


@dataclass(frozen=True)
class ProverbSettings:
    candidate_credit: float
    other_credit: float
    decay: float
    max_per_sentence: float
    excess_penalty: float
    repeat_penalty: float
    dump_penalty: float = 0.5  # per proverb copied from the candidate list
    max_per_text: int | None = None  # upper limit on the allowance, whatever the text length


@dataclass(frozen=True)
class ScaleSettings:
    """Similarities at or below `low` become 0, at or above `high` become 1, linear in between."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if not self.high > self.low:
            raise ValueError(f"scale needs high > low, got low={self.low}, high={self.high}")

    def apply(self, value: float) -> float:
        return min(1.0, max(0.0, (value - self.low) / (self.high - self.low)))


@dataclass(frozen=True)
class FitSettings(ScaleSettings):
    """`table`: the fit judged beforehand by an instruction model (spreekwoord.judge), looked up per
    (source, proverb). A pair missing from the table counts as fit 0, so the policy is pushed towards
    the judged candidates; `run.py judge-fit --generations` fills the gaps before an evaluation."""

    method: str = "embedding"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.method not in {"embedding", "nli", "table"}:
            raise ValueError(f"fit.method must be 'embedding', 'nli' or 'table', got {self.method!r}")


@dataclass(frozen=True)
class IntegrationSettings:
    """`placement` credits per proverb:
    - glued with a comma or dash onto an otherwise unchanged source sentence: `glued_credit`;
    - worked into a sentence that keeps at least `min_shared_words` content words of the source: 1;
    - a sentence of its own: 1 if it replaces the source sentence closest to its meaning (with
      `allow_replaced_sentence`), else `appended_credit`.
    Run v8-final (appended_credit 1) copied 86 of 100 dev texts word for word and added the proverb
    as an extra sentence, next to the source sentence that already said the same thing."""

    min_removed_words_per_proverb: int = 0
    floor: float = 0.0
    mode: str = "removed_words"
    glued_credit: float = 0.5
    unchanged_overlap: float = 0.8  # word overlap with a source sentence that counts as "unchanged"
    appended_credit: float = 1.0  # 1.0 keeps the first v8 behaviour
    min_shared_words: int = 0  # 0: any 3 words around the proverb count as "worked into a sentence"
    allow_replaced_sentence: bool = False  # a replaced sentence is no loss for faithfulness and coverage

    def __post_init__(self) -> None:
        if self.mode not in {"removed_words", "placement"}:
            raise ValueError(f"integration.mode must be 'removed_words' or 'placement', got {self.mode!r}")


@dataclass(frozen=True)
class LengthSettings:
    min_ratio: float
    max_ratio: float


@dataclass(frozen=True)
class FaithfulnessSettings:
    """`method: nli` (first v8 version): P(entailment) with the whole text as premise. On the v7 dev
    texts the NLI model gave 0.025 for a source sentence against its own source, so 91 of 100 texts
    got 0. `method: aligned`: content words per sentence, no model, Spearman 0.77 with the dev ratings
    of meaning kept (0.03 for `nli`)."""

    recall: ScaleSettings
    precision: ScaleSettings
    min_words: int = 3  # nli: shorter leftovers of a sentence are not checked for precision
    method: str = "nli"
    min_content_words: int = 2  # aligned: sentences with fewer content words are not checked

    def __post_init__(self) -> None:
        if self.method not in {"nli", "aligned"}:
            raise ValueError(f"faithfulness.method must be 'nli' or 'aligned', got {self.method!r}")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "FaithfulnessSettings":
        unknown = sorted(set(config) - {"recall", "precision", "min_words", "method", "min_content_words"})
        if unknown:
            raise ValueError(f"reward.faithfulness has unknown keys {unknown}")
        return cls(
            recall=ScaleSettings(**config["recall"]),
            precision=ScaleSettings(**config["precision"]),
            min_words=int(config.get("min_words", 3)),
            method=str(config.get("method", "nli")),
            min_content_words=int(config.get("min_content_words", 2)),
        )


@dataclass(frozen=True)
class FormSettings:
    duplicate: float = 0.5  # a sentence repeated more often than in the source
    repetition: float = 0.5  # a word pair added three or more times ("nou ja, nou ja, ...")
    slash: float = 0.25  # "stam/boom": a lexicon alternative copied as written
    unfinished: float = 0.5  # the source ends a sentence, the completion stops halfway
    min_repeats: int = 3


def completion_text(completion: Any) -> str:
    """The generated text, from a plain string or a trl conversational completion."""
    if isinstance(completion, str):
        return completion.strip()
    if isinstance(completion, list) and all(isinstance(m, Mapping) for m in completion):
        return "".join(str(m.get("content", "")) for m in completion).strip()
    raise TypeError(f"unsupported completion type {type(completion).__name__}")


_SENTENCE_END = re.compile(r"[.!?…]+(?=\s|$)")
_WORD = re.compile(r"\w+")
_QUOTES = "'\"“”‘’„«»"
_GLUE = ",;:-–—"
_DASH_AFTER = re.compile(rf"^[{re.escape(_QUOTES)}\s]*[-–—]")
_LINKS = {"en", "of", "maar", "ook", "zo", "zoals", "het", "is", "een", "de", "dat"}


def count_sentences(text: str) -> int:
    """Number of sentences, at least 1. A sentence ends in . ! ? or … followed by space or the end."""
    return max(1, len(_SENTENCE_END.findall(text.strip())))


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_END.split(text) if part.strip()]


def _sentence_ranges(text: str) -> list[tuple[int, int]]:
    """[start, end) of each sentence, end marks included."""
    ranges, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        ranges.append((start, match.end()))
        start = match.end()
    if text[start:].strip():
        ranges.append((start, len(text)))
    return ranges


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _matches(text: str) -> list[dict]:
    # Looked up on the module at call time, so the real matcher replaces the stub without changes here.
    return matching.find_proverbs(text)


def resolve_overlaps(matches: Sequence[Mapping[str, Any]], candidate_ids: Collection[str] = ()) -> list[dict]:
    """Where different proverbs overlap, keep the longest; on a tie, a candidate, then the lower id.

    The matcher reports overlaps between different proverbs (docs/interface.md), and run v7 earned
    credit twice for one "Beer op sokken" that two lexicon rows share.
    """
    candidates = set(candidate_ids)
    order = sorted(
        matches,
        key=lambda m: (
            -(m["span"][1] - m["span"][0]),
            m["proverb_id"] not in candidates,
            m["span"][0],
            m["proverb_id"],
        ),
    )
    kept: list[Mapping[str, Any]] = []
    for match in order:
        start, end = match["span"]
        if all(end <= k["span"][0] or start >= k["span"][1] for k in kept):
            kept.append(match)
    return [dict(m) for m in sorted(kept, key=lambda m: (m["span"], m["proverb_id"]))]


def proverb_score(
    completion: str,
    *,
    source_proverb_ids: Sequence[str],
    candidate_ids: Sequence[str],
    n_source_sentences: int,
    settings: ProverbSettings,
    matches: list[dict] | None = None,
    fit_by_id: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    if matches is None:
        matches = _matches(completion)
    already = set(source_proverb_ids)
    counts = Counter(m["proverb_id"] for m in matches if m["proverb_id"] not in already)
    new_ids = sorted(counts, key=lambda pid: min(m["span"][0] for m in matches if m["proverb_id"] == pid))
    candidates = set(candidate_ids)
    fit = fit_by_id or {}
    credits = sorted(
        (
            (settings.candidate_credit if pid in candidates else settings.other_credit) * fit.get(pid, 1.0)
            for pid in new_ids
        ),
        reverse=True,
    )
    allowed = max(1, math.ceil(settings.max_per_sentence * n_source_sentences))
    if settings.max_per_text is not None:
        allowed = min(allowed, settings.max_per_text)
    excess = max(0, len(credits) - allowed)
    repeats = sum(n - 1 for n in counts.values())
    score = sum(credit * settings.decay**i for i, credit in enumerate(credits[:allowed]))
    score -= settings.excess_penalty * excess + settings.repeat_penalty * repeats
    return {
        "score": float(score),
        "new_ids": new_ids,
        "candidate_hits": sum(pid in candidates for pid in new_ids),
        "allowed": allowed,
        "excess": excess,
        "repeats": repeats,
    }


def replace_spans(text: str, replacements: Sequence[tuple[Sequence[int], str]]) -> str:
    """Replace each [start, end) span with its text. A span overlapping an earlier one adds nothing."""
    pieces, position = [], 0
    for (start, end), replacement in sorted(replacements, key=lambda item: tuple(item[0])):
        if start >= position:
            pieces.append(text[position:start])
            pieces.append(replacement)
            position = end
        else:
            position = max(position, end)
    pieces.append(text[position:])
    return "".join(pieces)


def _plain(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


def is_dumped(match: Mapping[str, Any], completion: str, paraphrase: str) -> bool:
    """A proverb copied from the candidate list instead of used in a sentence: it is followed by a
    colon or by a dash (the "'Spreekwoord' - zin" header of run v7), or its paraphrase also appears."""
    after = completion[match["span"][1] :]
    if after.lstrip(_QUOTES + " ").startswith(":") or _DASH_AFTER.match(after):
        return True
    words = _plain(paraphrase).split()
    return len(words) >= 3 and " ".join(words[:4]) in _plain(completion)


def listed_proverbs(completion: str, added: Sequence[Mapping[str, Any]]) -> set[str]:
    """Proverbs in a sentence that holds two or more of them and almost nothing else, such as
    "'Wie zijn neus schendt...' en 'Het muist al wat van katten komt'."."""
    found: set[str] = set()
    for start, end in _sentence_ranges(completion):
        inside = [m for m in added if start <= m["span"][0] and m["span"][1] <= end]
        if len({m["proverb_id"] for m in inside}) < 2:
            continue
        rest = replace_spans(completion[start:end], [((m["span"][0] - start, m["span"][1] - start), " ") for m in inside])
        if len([w for w in _words(rest) if w not in _LINKS]) < 2:
            found.update(m["proverb_id"] for m in inside)
    return found


def meaning_score(
    completion: str,
    source: str,
    added_matches: Sequence[Mapping[str, Any]],
    paraphrases: Mapping[str, str],
    embedder: Any,
    settings: ScaleSettings,
) -> float:
    if not completion.strip():
        return 0.0
    expanded = replace_spans(
        completion, [(m["span"], paraphrases[m["proverb_id"]]) for m in added_matches]
    )
    return settings.apply(cosine(embedder, source, expanded))


# Function words that say nothing about content, for the aligned faithfulness check.
_FUNCTION_WORDS = frozenset(
    "aan als bij dan dat die door een het hij hun had heeft hebben haar ik je maar met mijn naar niet nog "
    "ons ook over tot uit van voor was wat we wel werd ze zij zijn er om op te in is de en "
    "want dus zoals omdat toch immers".split()  # connectors that work a proverb into a sentence
)


def _content_words(text: str) -> set[str]:
    return {w for w in _words(text) if len(w) > 2 and w not in _FUNCTION_WORDS}


def replaced_sentences(
    completion: str,
    source: str,
    added_matches: Sequence[Mapping[str, Any]],
    paraphrases: Mapping[str, str],
    embedder: Any,
) -> dict[str, int]:
    """proverb_id -> index of the source sentence it replaced: the sentence closest in meaning to the
    proverb (embedding of its paraphrase) when that sentence has mostly gone from the completion.
    The texts of person-a-teksten end with a literal moral; a proverb that takes its place replaces it."""
    sentences = _sentences(source)
    if not sentences or not added_matches:
        return {}
    kept = _content_words(replace_spans(completion, [(m["span"], " ") for m in added_matches]))
    replaced = {}
    for pid in dict.fromkeys(m["proverb_id"] for m in added_matches):
        best = max(range(len(sentences)), key=lambda i: cosine(embedder, paraphrases[pid], sentences[i]))
        words = _content_words(sentences[best])
        if words and len(words & kept) / len(words) < 0.5 and best not in replaced.values():
            replaced[pid] = best
    return replaced


def aligned_faithfulness(
    completion: str,
    source: str,
    added_matches: Sequence[Mapping[str, Any]],
    settings: FaithfulnessSettings,
    skip_sentences: Collection[int] = (),
) -> dict[str, float]:
    """Recall: mean share of each source sentence's content words still in the completion, leaving
    out sentences a proverb replaced. Precision: 1 - mean share of new content words per completion
    sentence (proverbs left out), so an invented sentence lowers it in proportion to its size."""
    stripped = replace_spans(completion, [(m["span"], " ") for m in added_matches])
    kept = _content_words(stripped)
    source_words = _content_words(source)
    recalls = [
        len(words & kept) / len(words)
        for i, words in enumerate(map(_content_words, _sentences(source)))
        if words and i not in skip_sentences
    ]
    novelties = [
        1.0 - len(words & source_words) / len(words)
        for words in map(_content_words, _sentences(stripped))
        if len(words) >= settings.min_content_words
    ]
    recall = float(mean(recalls)) if recalls else 1.0
    precision = 1.0 - float(mean(novelties)) if novelties else 1.0
    score = settings.recall.apply(recall) * settings.precision.apply(precision)
    return {"score": float(score), "recall": recall, "precision": precision}


def faithfulness_score(
    completion: str,
    source: str,
    added_matches: Sequence[Mapping[str, Any]],
    paraphrases: Mapping[str, str],
    nli: Any,
    settings: FaithfulnessSettings,
    skip_sentences: Collection[int] = (),
) -> dict[str, float]:
    """`aligned`: see aligned_faithfulness. `nli`: recall is the mean P(source sentence | completion
    with paraphrases), precision the lowest P(new sentence | source)."""
    if not completion.strip():
        return {"score": 0.0, "recall": 0.0, "precision": 0.0}
    if settings.method == "aligned":
        return aligned_faithfulness(completion, source, added_matches, settings, skip_sentences)
    if nli is None:
        raise ValueError("reward.faithfulness needs an `nli` section in the config")
    expanded = replace_spans(completion, [(m["span"], paraphrases[m["proverb_id"]]) for m in added_matches])
    source_sentences = _sentences(source) or [source]
    recall = float(mean(nli.entail([(expanded, sentence) for sentence in source_sentences])))
    stripped = replace_spans(completion, [(m["span"], " ") for m in added_matches])
    checked = [s for s in _sentences(stripped) if len(_words(s)) >= settings.min_words]
    precision = float(min(nli.entail([(source, s) for s in checked]))) if checked else 1.0
    score = settings.recall.apply(recall) * settings.precision.apply(precision)
    return {"score": float(score), "recall": recall, "precision": precision}


def fit_score(
    paraphrase: str,
    source: str,
    embedder: Any,
    settings: ScaleSettings,
    nli: Any = None,
    *,
    table: Any = None,
    proverb_id: str | None = None,
) -> float:
    """Best match of the paraphrase with the whole source or one sentence, so long texts are fair;
    or, with `method: table`, the judged fit of this proverb for this source."""
    method = getattr(settings, "method", "embedding")
    if method == "table":
        if table is None:
            raise ValueError("reward.fit.method 'table' needs a fit table (fit_judge section, run.py judge-fit)")
        judged = table.get(source, proverb_id)
        return 0.0 if judged is None else settings.apply(judged)
    parts = [source, *_sentences(source)]
    if method == "nli":
        if nli is None:
            raise ValueError("reward.fit.method 'nli' needs an `nli` section in the config")
        return settings.apply(float(max(nli.entail([(part, paraphrase) for part in parts]))))
    return settings.apply(max(cosine(embedder, paraphrase, part) for part in parts))


def _removed_words_integration(completion, source, added_matches, settings) -> float:
    n_new = len({m["proverb_id"] for m in added_matches})
    if n_new == 0:
        return 1.0
    if settings.min_removed_words_per_proverb <= 0:
        return 1.0
    remainder = replace_spans(completion, [(m["span"], " ") for m in added_matches])
    source_words = Counter(_WORD.findall(source.lower()))
    kept_words = Counter(_WORD.findall(remainder.lower()))
    removed = sum((source_words - kept_words).values())
    share = min(1.0, removed / (settings.min_removed_words_per_proverb * n_new))
    return settings.floor + (1.0 - settings.floor) * share


def is_glued(match: Mapping[str, Any], completion: str, source: str, settings: IntegrationSettings) -> bool:
    """A proverb stuck with a comma, colon or dash onto a source sentence that is otherwise unchanged:
    "Beer op sokken, de motor draait, maar ..."."""
    start, end = match["span"]
    sentence = next(((s, e) for s, e in _sentence_ranges(completion) if s <= start < e), (0, len(completion)))
    before = completion[sentence[0] : start].rstrip(_QUOTES + " ")
    after = completion[end : sentence[1]].lstrip(_QUOTES + " ")
    if not (after[:1] in set(_GLUE) or before[-1:] in set(_GLUE)):
        return False
    rest = set(_words(before + " " + after))
    if len(rest) < 3:
        return False  # the proverb is the sentence
    best = max((len(rest & set(_words(s))) / len(rest | set(_words(s))) for s in _sentences(source)), default=0.0)
    return best >= settings.unchanged_overlap


def placement(match: Mapping[str, Any], completion: str, source: str, settings: IntegrationSettings) -> str:
    """'glued', 'worked_in' or 'own_sentence' (see IntegrationSettings)."""
    if is_glued(match, completion, source, settings):
        return "glued"
    start, end = match["span"]
    s, e = next(((a, b) for a, b in _sentence_ranges(completion) if a <= start < b), (0, len(completion)))
    rest = completion[s:start] + " " + completion[end:e]
    if settings.min_shared_words > 0:
        worked_in = len(_content_words(rest) & _content_words(source)) >= settings.min_shared_words
    else:
        worked_in = len(_words(rest)) >= 3
    return "worked_in" if worked_in else "own_sentence"


def integration_score(
    completion: str,
    source: str,
    added_matches: Sequence[Mapping[str, Any]],
    settings: IntegrationSettings,
    replaced_ids: Collection[str] = (),
) -> float:
    if settings.mode == "removed_words":
        return _removed_words_integration(completion, source, added_matches, settings)
    if not added_matches:
        return 1.0
    replaced = set(replaced_ids)
    per_id: dict[str, float] = {}
    for match in added_matches:
        kind = placement(match, completion, source, settings)
        if kind == "glued":
            credit = settings.glued_credit
        elif kind == "own_sentence" and match["proverb_id"] not in replaced:
            credit = settings.appended_credit
        else:
            credit = 1.0
        per_id[match["proverb_id"]] = min(credit, per_id.get(match["proverb_id"], 1.0))
    return float(mean(per_id.values()))


@dataclass(frozen=True)
class CoverageSettings:
    max_removed_words_per_proverb: int
    low: float
    high: float


def coverage_score(
    completion: str,
    source: str,
    added_matches: Sequence[Mapping[str, Any]],
    settings: CoverageSettings | None,
    extra_allowance: int = 0,
) -> float:
    """Share of source words still present, beyond the words each added proverb may replace
    (plus `extra_allowance`: the words of sentences a proverb replaced)."""
    if settings is None:
        return 1.0
    source_words = Counter(_WORD.findall(source.lower()))
    total = sum(source_words.values())
    if total == 0:
        return 1.0
    remainder = replace_spans(completion, [(m["span"], " ") for m in added_matches])
    removed = sum((source_words - Counter(_WORD.findall(remainder.lower()))).values())
    allowance = settings.max_removed_words_per_proverb * len({m["proverb_id"] for m in added_matches}) + extra_allowance
    kept = 1.0 - max(0, removed - allowance) / total
    return ScaleSettings(settings.low, settings.high).apply(kept)


def length_score(completion: str, source: str, settings: LengthSettings) -> float:
    if not completion.strip():
        return -1.0
    ratio = len(completion.strip()) / max(1, len(source.strip()))
    if ratio < settings.min_ratio:
        penalty = (settings.min_ratio - ratio) / settings.min_ratio
    elif ratio > settings.max_ratio:
        penalty = (ratio - settings.max_ratio) / settings.max_ratio
    else:
        return 0.0
    return -min(1.0, penalty)


def form_flags(completion: str, source: str, settings: FormSettings) -> dict[str, bool]:
    def sentence_counts(text: str) -> Counter:
        return Counter(p for p in (_plain(s) for s in _sentences(text)) if len(p.split()) >= 4)

    def pair_counts(text: str) -> Counter:
        words = _words(text)
        return Counter(zip(words, words[1:]))

    in_completion, in_source = sentence_counts(completion), sentence_counts(source)
    pairs, source_pairs = pair_counts(completion), pair_counts(source)
    ends = tuple(".!?…" + _QUOTES + ")")
    return {
        "duplicate": any(n > in_source.get(s, 0) and n > 1 for s, n in in_completion.items()),
        "repetition": any(n - source_pairs.get(p, 0) >= settings.min_repeats for p, n in pairs.items()),
        "slash": bool(re.search(r"\w/\w", completion)) and not re.search(r"\w/\w", source),
        "unfinished": bool(completion.strip())
        and source.strip().endswith(ends)
        and not completion.strip().endswith(ends),
    }


def form_score(completion: str, source: str, settings: FormSettings | None) -> tuple[float, dict[str, bool]]:
    if settings is None:
        return 0.0, {}
    flags = form_flags(completion, source, settings)
    penalty = sum(getattr(settings, name) for name, on in flags.items() if on)
    return -min(1.0, penalty), flags


@dataclass(frozen=True)
class RewardSettings:
    base: float
    proverbs_weight: float
    length_weight: float
    proverb: ProverbSettings
    meaning: ScaleSettings
    fit: ScaleSettings
    integration: IntegrationSettings
    length: LengthSettings
    coverage: CoverageSettings | None = None
    faithfulness: FaithfulnessSettings | None = None
    form: FormSettings | None = None
    form_weight: float = 0.0

    @property
    def needs_nli(self) -> bool:
        nli_faithfulness = self.faithfulness is not None and self.faithfulness.method == "nli"
        return nli_faithfulness or getattr(self.fit, "method", "embedding") == "nli"

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "RewardSettings":
        if config.get("mode") == "insert":  # reward v9: spreekwoord.insertion
            from spreekwoord.insertion import InsertSettings

            return InsertSettings.from_config(config)  # type: ignore[return-value]
        if config.get("mode") == "choice":  # reward v10: spreekwoord.choice
            from spreekwoord.choice import ChoiceSettings

            return ChoiceSettings.from_config(config)  # type: ignore[return-value]
        if config.get("mode") not in (None, "rewrite"):
            raise ValueError(f"reward.mode must be 'rewrite', 'insert' or 'choice', got {config.get('mode')!r}")
        weights = dict(config.get("weights") or {})
        required, optional = {"base", "proverbs", "length"}, {"form"}
        if not required <= set(weights) <= required | optional:
            raise ValueError(
                f"reward.weights must name {sorted(required)} and may add {sorted(optional)}, got {sorted(weights)}"
            )
        form_weight = float(weights.get("form", 0.0))
        if form_weight and not config.get("form"):
            raise ValueError("reward.weights.form is set, so reward.form must be configured too")
        return cls(
            base=float(weights["base"]),
            proverbs_weight=float(weights["proverbs"]),
            length_weight=float(weights["length"]),
            proverb=ProverbSettings(**config["proverb"]),
            meaning=ScaleSettings(**config["meaning"]),
            fit=FitSettings(**config["fit"]),
            integration=IntegrationSettings(**config["integration"]),
            length=LengthSettings(**config["length"]),
            coverage=CoverageSettings(**config["coverage"]) if config.get("coverage") else None,
            faithfulness=FaithfulnessSettings.from_config(config["faithfulness"]) if config.get("faithfulness") else None,
            form=FormSettings(**config["form"]) if config.get("form") else None,
            form_weight=form_weight,
        )


def score_completion(
    completion: Any,
    *,
    source_text: str,
    candidate_ids: Sequence[str],
    source_proverb_ids: Sequence[str],
    settings: RewardSettings,
    paraphrases: Mapping[str, str],
    embedder: Any,
    nli: Any = None,
    ignored_ids: Collection[str] = frozenset(),
    fit_table: Any = None,
    place_table: Any = None,
    allow_text: bool = False,
) -> dict[str, Any]:
    """All components for one completion, with one find_proverbs call. allow_text: reward mode
    choice only, read full text when there is no short answer (old generations)."""
    text = completion_text(completion)
    if getattr(settings, "mode", None) == "choice":
        from spreekwoord.choice import score_choice

        return score_choice(
            text,
            source_text=source_text,
            candidate_ids=candidate_ids,
            source_proverb_ids=source_proverb_ids,
            settings=settings,
            paraphrases=paraphrases,
            embedder=embedder,
            ignored_ids=ignored_ids,
            fit_table=fit_table,
            place_table=place_table,
            allow_text=allow_text,
        )
    if getattr(settings, "mode", None) == "insert":
        from spreekwoord.insertion import score_insert

        return score_insert(
            text,
            source_text=source_text,
            candidate_ids=candidate_ids,
            source_proverb_ids=source_proverb_ids,
            settings=settings,
            ignored_ids=ignored_ids,
            fit_table=fit_table,
            place_table=place_table,
        )
    ignored = set(ignored_ids)
    matches = resolve_overlaps([m for m in _matches(text) if m["proverb_id"] not in ignored], candidate_ids)
    already = set(source_proverb_ids)
    added = [m for m in matches if m["proverb_id"] not in already]
    dumped = {m["proverb_id"] for m in added if is_dumped(m, text, paraphrases[m["proverb_id"]])}
    dumped |= listed_proverbs(text, added)
    # A dumped proverb earns no credit and counts as excess; the meaning checks still see it.
    matches = [m for m in matches if m["proverb_id"] not in dumped]
    fit_by_id = {
        pid: fit_score(paraphrases[pid], source_text, embedder, settings.fit, nli=nli, table=fit_table, proverb_id=pid)
        for pid in {m["proverb_id"] for m in added}
    }
    proverbs = proverb_score(
        text,
        source_proverb_ids=source_proverb_ids,
        candidate_ids=candidate_ids,
        n_source_sentences=count_sentences(source_text),
        settings=settings.proverb,
        matches=matches,
        fit_by_id=fit_by_id,
    )
    gain = proverbs["score"] - settings.proverb.dump_penalty * len(dumped)
    meaning = meaning_score(text, source_text, added, paraphrases, embedder, settings.meaning)
    kept_added = [m for m in added if m["proverb_id"] not in dumped]
    replaced = (
        replaced_sentences(text, source_text, kept_added, paraphrases, embedder)
        if settings.integration.allow_replaced_sentence
        else {}
    )
    if settings.faithfulness is not None:
        faith = faithfulness_score(
            text, source_text, added, paraphrases, nli, settings.faithfulness, skip_sentences=set(replaced.values())
        )
    else:
        faith = {"score": 1.0, "recall": None, "precision": None}
    added = kept_added
    integration = integration_score(text, source_text, added, settings.integration, replaced_ids=replaced)
    length = length_score(text, source_text, settings.length)
    sentences = _sentences(source_text)
    extra = sum(len(_WORD.findall(sentences[i])) for i in replaced.values())
    coverage = coverage_score(text, source_text, added, settings.coverage, extra_allowance=extra)
    form, flags = form_score(text, source_text, settings.form)
    total = (
        meaning
        * faith["score"]
        * coverage
        * (settings.base + settings.proverbs_weight * integration * max(gain, 0.0))
        + settings.proverbs_weight * min(gain, 0.0)
        + settings.length_weight * length
        + settings.form_weight * form
    )
    detail = {k: v for k, v in proverbs.items() if k != "score"}
    detail.update(
        fit_by_id=fit_by_id,
        recall=faith["recall"],
        precision=faith["precision"],
        replaced_sentences=replaced,
        placement={m["proverb_id"]: placement(m, text, source_text, settings.integration) for m in added}
        if settings.integration.mode == "placement"
        else {},
        form_flags=flags,
        dumped_ids=sorted(dumped),
    )
    return {
        "proverbs": gain,
        "meaning": meaning,
        "fit": mean(fit_by_id.values()) if fit_by_id else 0.0,
        "integration": integration,
        "length": length,
        "coverage": coverage,
        "dumped": float(len(dumped)),
        "faithfulness": float(faith["score"]),
        "form": float(form),
        "total": float(total),
        "detail": detail,
        "matches": matches,
    }


@dataclass
class RewardResources:
    """What the reward needs besides its settings, built once per process."""

    paraphrases: dict[str, str]
    embedder: Any
    nli: Any = None
    ignored_ids: frozenset[str] = field(default_factory=frozenset)
    fit_table: Any = None
    entries: dict[str, Any] = field(default_factory=dict)  # proverb_id -> lexicon row, for readable output
    place_table: Any = None  # reward.mode insert


def build_resources(config: Mapping[str, Any]) -> RewardResources:
    from spreekwoord.data import read_lexicon
    from spreekwoord.lexicon_filter import ignored_ids
    from spreekwoord.semantic import build_embedder, build_nli

    lexicon = read_lexicon()
    settings = RewardSettings.from_config(config["reward"])
    # The NLI model is loaded only when the reward uses it (fit.method nli or faithfulness.method nli).
    nli = build_nli(config.get("nli")) if settings.needs_nli else None
    if settings.needs_nli and nli is None:
        raise ValueError("the reward uses NLI (fit.method 'nli' or faithfulness); add an `nli` section")
    fit_table = None
    if getattr(settings.fit, "method", "") == "table":
        from spreekwoord.judge import FitTable, table_path

        fit_table = FitTable.load(table_path(config))
    place_table = None
    if getattr(settings, "mode", None) == "insert" or getattr(settings, "place_method", None) == "table":
        from spreekwoord.insertion import PlaceTable
        from spreekwoord.judge import place_table_path

        place_table = PlaceTable.load(place_table_path(config))
    embedder = build_embedder(config["embedder"])
    if getattr(settings, "place_method", None) == "rule" and (settings.rule.embedder != "reward" or settings.rule.embedder_device):
        # Reward mode choice: the embedder only decides the moral, so the one the rule asks for.
        from spreekwoord.moral import moral_embedder

        embedder = moral_embedder(config, settings.rule.embedder, settings.rule.embedder_device)
    return RewardResources(
        paraphrases={entry["proverb_id"]: entry["paraphrase"] for entry in lexicon},
        embedder=embedder,
        nli=nli,
        ignored_ids=ignored_ids(lexicon, config),
        fit_table=fit_table,
        entries={entry["proverb_id"]: entry for entry in lexicon},
        place_table=place_table,
    )


def make_reward_funcs(
    config: Mapping[str, Any],
    *,
    paraphrases: Mapping[str, str],
    embedder: Any,
    nli: Any = None,
    ignored_ids: Collection[str] = frozenset(),
    fit_table: Any = None,
    place_table: Any = None,
):
    """One reward function for trl.GRPOTrainer, and its weight.

    It is a single function because meaning multiplies the other parts, which separate weighted trl
    reward functions cannot express. The parts are logged through trl's log_metric kwarg.
    """
    settings = RewardSettings.from_config(config)
    if settings.needs_nli and nli is None:
        raise ValueError("the reward uses NLI (fit.method 'nli' or faithfulness); pass an nli scorer")
    if getattr(settings.fit, "method", "") == "table" and fit_table is None:
        raise ValueError("reward.fit.method 'table' needs a fit table; pass fit_table")
    if getattr(settings, "mode", None) == "insert" and place_table is None:
        raise ValueError("reward.mode 'insert' needs a place table (run.py judge-place); pass place_table")
    if getattr(settings, "place_method", None) == "table" and place_table is None:
        raise ValueError("reward.place.method 'table' needs a place table (run.py judge-place); pass place_table")
    ignored = frozenset(ignored_ids)

    def reward_total(completions, source_text, candidate_ids, source_proverb_ids, log_metric=None, **_):
        results = [
            score_completion(
                completion,
                source_text=source,
                candidate_ids=candidates,
                source_proverb_ids=in_source,
                settings=settings,
                paraphrases=paraphrases,
                embedder=embedder,
                nli=nli,
                ignored_ids=ignored,
                fit_table=fit_table,
                place_table=place_table,
            )
            for completion, source, candidates, in_source in zip(
                completions, source_text, candidate_ids, source_proverb_ids, strict=True
            )
        ]
        if log_metric is not None and results:
            for name in COMPONENTS:
                log_metric(f"reward_parts/{name}", mean(r[name] for r in results))
            if getattr(settings, "mode", None) == "choice":
                from spreekwoord.choice import choice_metrics

                for name, value in choice_metrics(results).items():
                    log_metric(name, value)
        return [r["total"] for r in results]

    return [reward_total], [1.0]
