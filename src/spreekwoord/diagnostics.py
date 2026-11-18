"""Checks to run before training: the reward against ratings, and the lexicon for suspect entries.

`reward_check` scores a generations file with the current reward settings and compares the result
with ratings of the same rewrites, so a reward change can be judged in minutes instead of a training
run. Use it on the dev split only (AGENTS.md rule 4). Ratings by a model, such as the Claude ratings
of run v7, are a first check; people's ratings (`rating-sheet`, `validate-metric`) remain the
validation that counts.

`audit_lexicon` lists entries that are likely no proverb, or that the matcher and the reward cannot
tell apart. It changes nothing: people decide, and either fix the lexicon (Person A) or list ids in
`lexicon_filter.exclude_ids`.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

# Human scale -> reward components it is compared with. Both the Claude sheet's column names and the
# rating-sheet names are accepted.
SCALE_ALIASES = {
    "totaal": "totaal",
    "total": "totaal",
    "context": "betekenis",
    "contextbehoud": "betekenis",
    "betekenis": "betekenis",
    "toepasselijkheid": "passendheid",
    "passendheid": "passendheid",
    "herschrijving": "natuurlijkheid",
    "natuurlijkheid": "natuurlijkheid",
}
COMPARED = {
    "totaal": ("total",),
    "betekenis": ("meaning", "faithfulness", "coverage"),
    "passendheid": ("fit",),
    "natuurlijkheid": ("integration", "form"),
}


def read_human_scores(path: str | Path) -> dict[str, dict[str, float]]:
    """text_id -> {scale: score}. Without a totaal column, totaal is the sum of the other scales."""
    text = Path(path).read_text(encoding="utf-8-sig")
    header = text.split("\n", 1)[0]
    delimiter = ";" if header.count(";") >= max(header.count(","), header.count("\t")) else (
        "\t" if header.count("\t") > header.count(",") else ","
    )
    scores: dict[str, dict[str, float]] = {}
    for line, row in enumerate(csv.DictReader(text.splitlines(), delimiter=delimiter), start=2):
        # Extra cells (a ; inside a comment) land under the key None; they are not scores.
        row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if isinstance(k, str) and isinstance(v, (str, type(None)))}
        text_id = row.get("text_id") or row.get("tekst") or row.get("id")
        if not text_id:
            raise ValueError(f"{path}:{line}: no text_id")
        values = {}
        for column, value in row.items():
            scale = SCALE_ALIASES.get(column.split(" ")[0])
            if scale and value:
                values[scale] = float(value.replace(",", "."))
        if not values:
            raise ValueError(f"{path}:{line}: no score columns; expected some of {sorted(SCALE_ALIASES)}")
        if "totaal" not in values:
            values["totaal"] = sum(values.values())
        scores[text_id] = values
    return scores


def pairwise_agreement(reward: list[float], human: list[float]) -> float:
    """Share of pairs with different human scores that the reward orders the same way (ties 0.5)."""
    agree = total = 0.0
    for i in range(len(reward)):
        for j in range(i + 1, len(reward)):
            if human[i] == human[j]:
                continue
            total += 1
            same = (reward[i] - reward[j]) * (human[i] - human[j])
            agree += 1.0 if same > 0 else 0.5 if same == 0 else 0.0
    return agree / total if total else float("nan")


def reward_check(
    generations: str | Path,
    human: str | Path,
    config: dict[str, Any],
    *,
    out: str | Path | None = None,
    resamples: int = 2000,
) -> tuple[Path, dict[str, Any]]:
    from scipy.stats import rankdata

    from spreekwoord.evaluation import score_rows
    from spreekwoord.runmeta import run_metadata, write_meta
    from spreekwoord.validation import _bootstrap, _spearman

    generations = Path(generations)
    rows = [json.loads(line) for line in generations.read_text(encoding="utf-8").splitlines() if line.strip()]
    ratings = read_human_scores(human)
    rows = [r for r in rows if r["text_id"] in ratings]
    if len(rows) < 10:
        raise ValueError(f"only {len(rows)} generations have ratings; need at least 10")
    scored = {s["text_id"]: s for s in score_rows(rows, config)}
    ids = [r["text_id"] for r in rows]

    correlations = {}
    for scale, components in COMPARED.items():
        rated = [i for i in ids if scale in ratings[i]]
        if len(rated) < 5:
            continue
        for component in components:
            xs = [scored[i][component] for i in rated]
            ys = [ratings[i][scale] for i in rated]
            low, high = _bootstrap(xs, ys, _spearman, seed=config["seed"], resamples=resamples)
            correlations[f"{component} vs {scale}"] = {
                "n": len(rated),
                "spearman": _spearman(xs, ys),
                "ci_low": low,
                "ci_high": high,
            }

    totals = [scored[i]["total"] for i in ids]
    human_totals = [ratings[i]["totaal"] for i in ids]
    reward_rank = rankdata(totals) / len(ids)
    human_rank = rankdata(human_totals) / len(ids)
    gaps = sorted(zip(ids, reward_rank - human_rank), key=lambda pair: -abs(pair[1]))[:10]
    by_id = {r["text_id"]: r for r in rows}
    report = {
        "generations": str(generations),
        "ratings": str(human),
        "n": len(ids),
        "spearman_total": correlations.get("total vs totaal", {}).get("spearman"),
        "pairwise_agreement_total": pairwise_agreement(totals, human_totals),
        "correlations": correlations,
        "mean": {k: mean(scored[i][k] for i in ids) for k in ("total", "meaning", "faithfulness", "fit", "integration", "form")},
        "largest_disagreements": [
            {
                "text_id": i,
                "kind": "reward too high" if gap > 0 else "reward too low",
                "reward_total": scored[i]["total"],
                "human_totaal": ratings[i]["totaal"],
                "proverbs_used": [
                    {k: p[k] for k in ("proverb_id", "form", "fit", "dumped")} for p in scored[i].get("proverbs_used", [])
                ],
                "completion": by_id[i]["completion"],
            }
            for i, gap in gaps
        ],
        "note": "Ratings by a model are a first check only; validate with people (rating-sheet).",
    }
    out = Path(out) if out else generations.with_name(generations.name.removesuffix(".jsonl") + ".reward_check.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    scores_path = out.with_name(out.name.removesuffix(".json") + ".scores.jsonl")
    scores_path.write_text("".join(json.dumps(scored[i], ensure_ascii=False) + "\n" for i in ids), encoding="utf-8")
    write_meta(out, run_metadata(config, step="reward-check", generations=str(generations), ratings=str(human)))
    return out, report


_WORD = re.compile(r"\w+")


def audit_lexicon(
    config: dict[str, Any], *, scores: list[str | Path] = (), out: str | Path | None = None
) -> Path:
    """Write a review list of suspect lexicon entries (JSON and a ;-separated CSV for Excel)."""
    from spreekwoord.data import read_lexicon
    from spreekwoord.lexicon_filter import display_form, form_words, ignored_ids
    from spreekwoord.paths import load_paths

    lexicon = read_lexicon()
    ignored = ignored_ids(lexicon, config)
    forms: dict[str, list[str]] = defaultdict(list)
    meanings: dict[str, list[str]] = defaultdict(list)
    for entry in lexicon:
        forms[" ".join(_WORD.findall(display_form(entry["canonical_form"]).lower()))].append(entry["proverb_id"])
        meanings[" ".join(_WORD.findall(entry["paraphrase"].lower()))].append(entry["proverb_id"])

    used: Counter = Counter()
    for path in scores:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                used.update(json.loads(line)["detail"]["new_ids"])

    flagged = []
    for entry in lexicon:
        pid, form = entry["proverb_id"], entry["canonical_form"]
        key = " ".join(_WORD.findall(display_form(form).lower()))
        reasons = []
        if form_words(form) < 2:
            reasons.append("form of one word: matches ordinary text")
        if form_words(form) == 2 and not re.search(r"\b(is|zijn|heeft|hebben|gaat|komt|staat)\b", form.lower()):
            reasons.append("form of two words: check that it is a saying")
        if "/" in form:
            reasons.append("alternatives with '/' in the canonical form")
        if len(forms[key]) > 1:
            reasons.append(f"same form as {sorted(set(forms[key]) - {pid})}")
        meaning_key = " ".join(_WORD.findall(entry["paraphrase"].lower()))
        if len(meanings[meaning_key]) > 1:
            reasons.append(f"same meaning as {sorted(set(meanings[meaning_key]) - {pid})}")
        if len(_WORD.findall(entry["paraphrase"])) < 3:
            reasons.append("meaning of fewer than three words")
        if used and used[pid] >= max(5, 0.05 * sum(used.values())):
            reasons.append(f"used {used[pid]} times in the scored generations")
        if reasons:
            flagged.append(
                {
                    "proverb_id": pid,
                    "canonical_form": form,
                    "paraphrase": entry["paraphrase"],
                    "already_excluded": pid in ignored,
                    "times_used": used.get(pid, 0),
                    "reasons": reasons,
                }
            )

    out = Path(out) if out else load_paths()["outputs_dir"] / "diagnostics" / "lexicon_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "lexicon_rows": len(lexicon),
        "flagged": len(flagged),
        "already_excluded": len(ignored),
        "entries": flagged,
        "note": "Review by hand. This list changes nothing; put ids to leave out in lexicon_filter.exclude_ids.",
    }
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with out.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(["proverb_id", "canonical_form", "paraphrase", "times_used", "reasons", "besluit (uitsluiten j/n)"])
        for item in flagged:
            writer.writerow(
                [item["proverb_id"], item["canonical_form"], item["paraphrase"], item["times_used"], " | ".join(item["reasons"]), ""]
            )
    return out
