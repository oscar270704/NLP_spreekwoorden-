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


def goal_path(split: str) -> Path:
    """<split>_doelen.jsonl next to the split file: text_id -> the proverb the text was written for."""
    from spreekwoord.data import split_path

    path = split_path(split)
    return path.with_name(f"{split}_doelen.jsonl")


def read_goals(split: str) -> dict[str, str]:
    path = goal_path(split)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: this split has no target proverbs")
    goals = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            row = json.loads(line)
            if row["text_id"] in goals:
                raise ValueError(f"{path}:{number}: duplicate text_id {row['text_id']!r}")
            goals[row["text_id"]] = row["proverb_id"]
    return goals


def goal_check(config: dict[str, Any], split: str = "dev", *, out: str | Path | None = None) -> tuple[Path, dict[str, Any]]:
    """How well retrieval and the fit judge find each text's target proverb (<split>_doelen.jsonl).

    The target is one fitting answer, not the only one (configs/texts_claude.yaml), so every share
    here is a lower bound. Reported, for the first-stage pool, the reranked list and the final
    candidates: whether the target is in it and at which rank; and for the judge: the target's fit
    and the share of other pool proverbs it scores above (0.5 = no better than chance).
    """
    from spreekwoord import matching
    from spreekwoord.data import read_split
    from spreekwoord.examples import select_candidates
    from spreekwoord.judge import FitTable, table_path
    from spreekwoord.lexicon_filter import describe
    from spreekwoord.paths import load_paths
    from spreekwoord.retrieval import build_retriever
    from spreekwoord.runmeta import run_metadata, write_meta

    rows = read_split(split)
    goals = read_goals(split)
    missing_goal = [r["text_id"] for r in rows if r["text_id"] not in goals]
    if missing_goal:
        raise ValueError(f"{len(missing_goal)} {split} texts have no target, e.g. {missing_goal[:3]}")
    rerank = dict(config["retrieval"].get("rerank") or {})
    pool_size = int(rerank.get("pool", 20))
    first_settings = {k: v for k, v in config["retrieval"].items() if k != "rerank"}
    first = build_retriever({**config, "retrieval": first_settings})
    final = build_retriever(config)
    table = FitTable.load(table_path(config)) if (config.get("fit_judge")) else None
    share = config["retrieval"].get("max_candidate_share") if split == "train" else None
    selected = {r["text_id"]: c for r, (_, c) in zip(rows, select_candidates(rows, final, share), strict=True)}

    per_text, unknown_goal, unjudged = [], 0, 0
    for row in rows:
        goal = goals[row["text_id"]]
        if goal not in final._by_id:
            unknown_goal += 1  # not in the lexicon of this run, or left out by lexicon_filter
        in_source = {m["proverb_id"] for m in matching.find_proverbs(row["text"])}
        pool = first.ranked(row["text"], exclude=in_source)[:pool_size]
        reranked = final.ranked(row["text"], exclude=in_source) if rerank else pool
        candidates = selected[row["text_id"]]
        item = {
            "text_id": row["text_id"],
            "goal": describe(goal, final._by_id),
            "goal_in_pool": goal in pool,
            "goal_pool_rank": pool.index(goal) + 1 if goal in pool else None,
            "goal_in_candidates": goal in candidates,
            "goal_first_stage_top_k": goal in pool[: final.top_k],
            "goal_reranked_rank": reranked.index(goal) + 1 if goal in reranked else None,
            "candidates": [describe(p, final._by_id) for p in candidates],
        }
        if table is not None and goal in pool:
            fits = {p: table.get(row["text"], p) for p in pool}
            unjudged += sum(v is None for v in fits.values())
            goal_fit = fits[goal]
            others = [v for p, v in fits.items() if p != goal and v is not None]
            if goal_fit is not None:
                item["goal_fit"] = goal_fit
                item["goal_beats_others"] = (
                    (sum(goal_fit > v for v in others) + 0.5 * sum(goal_fit == v for v in others)) / len(others)
                    if others else None
                )
                item["goal_fit_rank"] = 1 + sum(v > goal_fit for v in others)
        per_text.append(item)

    def share_of(key):
        return mean(bool(t[key]) for t in per_text)

    in_pool = [t for t in per_text if t["goal_in_pool"]]
    judged = [t for t in in_pool if "goal_fit" in t]
    min_fit = float(rerank.get("min_fit", 0.0))
    report = {
        "split": split,
        "texts": len(per_text),
        "distinct_goals": len(set(goals[t["text_id"]] for t in per_text)),
        "goals_not_in_lexicon": unknown_goal,
        "pool_size": pool_size,
        "top_k": final.top_k,
        "goal_in_pool": share_of("goal_in_pool"),
        "goal_in_first_stage_top_k": share_of("goal_first_stage_top_k"),
        "goal_in_candidates": share_of("goal_in_candidates"),
        "judge": {
            "texts_with_goal_judged": len(judged),
            "pairs_missing_from_table": unjudged,
            "mean_goal_fit": mean(t["goal_fit"] for t in judged) if judged else None,
            "share_goal_fit_at_least_min_fit": mean(t["goal_fit"] >= min_fit for t in judged) if judged else None,
            "goal_beats_other_pool_proverbs": mean(t["goal_beats_others"] for t in judged if t["goal_beats_others"] is not None)
            if judged else None,
            "goal_ranked_first_by_judge": mean(t["goal_fit_rank"] == 1 for t in judged) if judged else None,
        },
        "note": "The target is one fitting proverb, not the only one, so these shares are lower bounds.",
    }
    out = Path(out) if out else load_paths()["outputs_dir"] / "diagnostics" / f"goal_check_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**report, "per_text": per_text}, indent=2, ensure_ascii=False), encoding="utf-8")
    write_meta(out, run_metadata(config, step="goal-check", split=split))
    return out, report

