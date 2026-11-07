"""Reward for rewriting Dutch text with fitting proverbs while keeping its meaning.

    total = meaning * coverage * (base + proverbs_weight * integration * max(gain, 0))
            + proverbs_weight * min(gain, 0) + length_weight * length

- meaning (0..1): similarity between the source and the completion, with each added proverb
  replaced by its paraphrase. It multiplies the rest, so proverbs cannot buy back lost meaning.
- gain: credit per added proverb, scaled by how well its paraphrase fits the source, with
  diminishing returns, a density allowance, and penalties for excess and repeats.
- coverage (0..1): how much of the source is still there. Each added proverb may replace a few
  words; dropping more (run v6 cut off the last sentences) lowers the whole reward.
- integration (floor..1): how much source wording the proverbs replaced. Pasting a proverb next to an
  unchanged source earns only the floor, so replacing wording always pays more.
- length (-1..0): penalty outside a length-ratio band; -1 for an empty completion.

Known limits: embeddings can miss negation ("wel" against "niet"), and a completion can still drop
a few unrelated words to raise integration. Human validation has to check both.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Any

from spreekwoord import matching
from spreekwoord.semantic import cosine

COMPONENTS = ("proverbs", "meaning", "fit", "integration", "coverage", "length", "dumped")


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

    def apply(self, value: float) -> float:
        return min(1.0, max(0.0, (value - self.low) / (self.high - self.low)))


@dataclass(frozen=True)
class IntegrationSettings:
    min_removed_words_per_proverb: int
    floor: float = 0.0


@dataclass(frozen=True)
class LengthSettings:
    min_ratio: float
    max_ratio: float


def completion_text(completion: Any) -> str:
    """The generated text, from a plain string or a trl conversational completion."""
    if isinstance(completion, str):
        return completion.strip()
    if isinstance(completion, list) and all(isinstance(m, Mapping) for m in completion):
        return "".join(str(m.get("content", "")) for m in completion).strip()
    raise TypeError(f"unsupported completion type {type(completion).__name__}")


_SENTENCE_END = re.compile(r"[.!?…]+(?=\s|$)")
_WORD = re.compile(r"\w+")


def count_sentences(text: str) -> int:
    """Number of sentences, at least 1. A sentence ends in . ! ? or … followed by space or the end."""
    return max(1, len(_SENTENCE_END.findall(text.strip())))


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_END.split(text) if part.strip()]


def _matches(text: str) -> list[dict]:
    # Looked up on the module at call time, so the real matcher replaces the stub without changes here.
    return matching.find_proverbs(text)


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
    colon, or its paraphrase also appears in the completion."""
    if completion[match["span"][1] :].lstrip().startswith(":"):
        return True
    words = _plain(paraphrase).split()
    return len(words) >= 3 and " ".join(words[:4]) in _plain(completion)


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


def fit_score(paraphrase: str, source: str, embedder: Any, settings: ScaleSettings) -> float:
    """Best match of the paraphrase with the whole source or one sentence, so long texts are fair."""
    parts = [source, *_sentences(source)]
    return settings.apply(max(cosine(embedder, paraphrase, part) for part in parts))


def integration_score(
    completion: str,
    source: str,
    added_matches: Sequence[Mapping[str, Any]],
    settings: IntegrationSettings,
) -> float:
    """Share of the expected source words that no longer appear next to the added proverbs."""
    n_new = len({m["proverb_id"] for m in added_matches})
    if n_new == 0:
        return 1.0
    remainder = replace_spans(completion, [(m["span"], " ") for m in added_matches])
    source_words = Counter(_WORD.findall(source.lower()))
    kept_words = Counter(_WORD.findall(remainder.lower()))
    removed = sum((source_words - kept_words).values())
    share = min(1.0, removed / (settings.min_removed_words_per_proverb * n_new))
    return settings.floor + (1.0 - settings.floor) * share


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
) -> float:
    """Share of source words still present, beyond the words each added proverb may replace."""
    if settings is None:
        return 1.0
    source_words = Counter(_WORD.findall(source.lower()))
    total = sum(source_words.values())
    if total == 0:
        return 1.0
    remainder = replace_spans(completion, [(m["span"], " ") for m in added_matches])
    removed = sum((source_words - Counter(_WORD.findall(remainder.lower()))).values())
    allowance = settings.max_removed_words_per_proverb * len({m["proverb_id"] for m in added_matches})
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

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "RewardSettings":
        weights = dict(config.get("weights") or {})
        expected = {"base", "proverbs", "length"}
        if set(weights) != expected:
            raise ValueError(f"reward.weights must name exactly {sorted(expected)}, got {sorted(weights)}")
        return cls(
            base=float(weights["base"]),
            proverbs_weight=float(weights["proverbs"]),
            length_weight=float(weights["length"]),
            proverb=ProverbSettings(**config["proverb"]),
            meaning=ScaleSettings(**config["meaning"]),
            fit=ScaleSettings(**config["fit"]),
            integration=IntegrationSettings(**config["integration"]),
            length=LengthSettings(**config["length"]),
            coverage=CoverageSettings(**config["coverage"]) if config.get("coverage") else None,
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
) -> dict[str, Any]:
    """All components for one completion, with one find_proverbs call."""
    text = completion_text(completion)
    matches = _matches(text)
    already = set(source_proverb_ids)
    added = [m for m in matches if m["proverb_id"] not in already]
    dumped = {m["proverb_id"] for m in added if is_dumped(m, text, paraphrases[m["proverb_id"]])}
    # A dumped proverb earns no credit and counts as excess; the meaning check still sees it.
    matches = [m for m in matches if m["proverb_id"] not in dumped]
    fit_by_id = {
        pid: fit_score(paraphrases[pid], source_text, embedder, settings.fit)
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
    added = [m for m in added if m["proverb_id"] not in dumped]
    integration = integration_score(text, source_text, added, settings.integration)
    length = length_score(text, source_text, settings.length)
    coverage = coverage_score(text, source_text, added, settings.coverage)
    total = (
        meaning * coverage * (settings.base + settings.proverbs_weight * integration * max(gain, 0.0))
        + settings.proverbs_weight * min(gain, 0.0)
        + settings.length_weight * length
    )
    return {
        "proverbs": gain,
        "meaning": meaning,
        "fit": mean(fit_by_id.values()) if fit_by_id else 0.0,
        "integration": integration,
        "length": length,
        "coverage": coverage,
        "dumped": float(len(dumped)),
        "total": float(total),
        "detail": {k: v for k, v in proverbs.items() if k != "score"},
        "matches": matches,
    }


def make_reward_funcs(
    config: Mapping[str, Any], *, paraphrases: Mapping[str, str], embedder: Any
):
    """One reward function for trl.GRPOTrainer, and its weight.

    It is a single function because meaning multiplies the other parts, which separate weighted trl
    reward functions cannot express. The parts are logged through trl's log_metric kwarg.
    """
    settings = RewardSettings.from_config(config)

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
            )
            for completion, source, candidates, in_source in zip(
                completions, source_text, candidate_ids, source_proverb_ids, strict=True
            )
        ]
        if log_metric is not None and results:
            for name in COMPONENTS:
                log_metric(f"reward_parts/{name}", mean(r[name] for r in results))
        return [r["total"] for r in results]

    return [reward_total], [1.0]
