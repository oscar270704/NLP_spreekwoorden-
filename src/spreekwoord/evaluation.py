"""Score generations with the reward parts, and compare two models. Runs on CPU."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from collections.abc import Mapping
from statistics import mean
from typing import Any

from spreekwoord.reward import COMPONENTS, RewardSettings, score_completion

COMPARED_METRICS = (*COMPONENTS, "total", "new_proverbs")


def score_rows(rows: list[dict[str, Any]], config: dict[str, Any], resources=None) -> list[dict[str, Any]]:
    """Reward components for generation rows (text_id, source_text, candidate_ids,
    source_proverb_ids, completion), with the reward settings of `config`."""
    from spreekwoord.reward import build_resources

    from spreekwoord.lexicon_filter import describe

    settings = RewardSettings.from_config(config["reward"])
    resources = resources or build_resources(config)
    scored = []
    for row in rows:
        # Reward mode choice: the short answer when the file has one, else the text (old generations).
        has_answer = row.get("answer") is not None
        result = score_completion(
            row["answer"] if has_answer else row["completion"],
            source_text=row["source_text"],
            candidate_ids=row["candidate_ids"],
            source_proverb_ids=row.get("source_proverb_ids") or [],
            settings=settings,
            paraphrases=resources.paraphrases,
            embedder=resources.embedder,
            nli=resources.nli,
            ignored_ids=resources.ignored_ids,
            fit_table=resources.fit_table,
            place_table=resources.place_table,
            allow_text=not has_answer,
        )
        scored.append(_with_names({"text_id": row["text_id"], **result}, row, resources.entries, describe))
    return scored


def _with_names(scored: dict[str, Any], row: Mapping[str, Any], entries, describe) -> dict[str, Any]:
    """Add the proverbs by name next to their ids: the candidates offered, and those the completion
    used, with fit and whether they counted as dumped."""
    detail = scored["detail"]
    dumped = set(detail.get("dumped_ids") or ())
    matched = {m["proverb_id"]: m["matched_text"] for m in scored["matches"]}
    scored["candidates"] = [describe(pid, entries) for pid in row.get("candidate_ids") or []]
    scored["proverbs_used"] = [
        {
            **describe(pid, entries),
            "matched_text": matched.get(pid),
            "fit": (detail.get("fit_by_id") or {}).get(pid),
            "dumped": pid in dumped,
        }
        for pid in [*detail["new_ids"], *sorted(dumped - set(detail["new_ids"]))]
    ]
    return scored


def _insert_report(scored: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Reward mode insert: how often the gate held, and where the proverbs went."""
    if not scored or "valid" not in scored[0]["detail"]:
        return None

    def where(source: str, slot: str) -> str:
        from spreekwoord.insertion import sentences

        n, index = len(sentences(source)), int(slot[3:])
        if slot.startswith("rep"):
            return "vervangt de laatste zin" if index == n - 1 else "vervangt een andere zin"
        return {0: "vooraan", n: "achteraan"}.get(index, "tussen twee zinnen")

    valid = [s["detail"]["valid"] for s in scored]
    places = Counter(
        where(r["source_text"], slot) for s, r in zip(scored, rows) for slot in s["detail"]["slots"].values()
    )
    problems = Counter(re.sub(r"\d+(-\d+)?", "N", p.split(":")[0]) for s in scored for p in s["detail"]["problems"])
    return {
        "share_valid": mean(valid),
        "share_valid_with_proverb": mean(v and bool(s["detail"]["new_ids"]) for v, s in zip(valid, scored)),
        "mean_place": mean(s["integration"] for s in scored if s["detail"]["new_ids"]) if any(s["detail"]["new_ids"] for s in scored) else None,
        "places": dict(places.most_common()),
        "problems": dict(problems.most_common(10)),
        "missing_place": sum(len(s["detail"]["missing_place"]) for s in scored),
    }


def _choice_report(scored: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Reward mode choice: what kind of answers, which places, and the position check."""
    details = [s["detail"].get("choice") for s in scored]
    if not details or details[0] is None:
        return None
    from spreekwoord.choice import choice_metrics

    problems = Counter(d["problem"] for d in details if d["problem"])
    # Per place the best choice asks for: how often the model chose that place (recall).
    by_best: dict[str, list[bool]] = {}
    for d in details:
        if d["best"] is not None:
            by_best.setdefault(d["best"]["slot"], []).append(d["slot_name"] == d["best"]["slot"])
    return {
        "kinds": dict(Counter(d["kind"] for d in details).most_common()),
        "places": dict(Counter(d["slot_name"] or "geen" for d in details if d["kind"] != "unparsed").most_common()),
        "candidate_numbers": dict(sorted(Counter(d["index"] for d in details if d["index"]).items())),
        "best_choice_places": dict(Counter((d["best"] or {}).get("slot", "geen") for d in details).most_common()),
        "place_recall": {slot: sum(hits) / len(hits) for slot, hits in sorted(by_best.items())},
        **{k.removeprefix("choice/"): v for k, v in choice_metrics(scored).items()},
        "problems": dict(problems.most_common(10)),
        "note": "first_candidate near 1/3 means no position bias with three shuffled candidates; "
        "best_fit and matches_best compare with the judge's tables, not with people.",
    }


def evaluate(generations: Path, config: dict[str, Any]) -> Path:
    from spreekwoord.runmeta import read_sidecar, run_metadata, write_meta
    from spreekwoord.textgen import meta_reason

    generations = Path(generations)
    rows = [json.loads(line) for line in generations.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError(f"{generations} has no rows")
    scored = score_rows(rows, config)

    stem = generations.name.removesuffix(".jsonl")
    scores_path = generations.with_name(f"{stem}.scores.jsonl")
    scores_path.write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in scored), encoding="utf-8"
    )

    n_new = [len(s["detail"]["new_ids"]) for s in scored]
    used = Counter(pid for s in scored for pid in s["detail"]["new_ids"])
    report = {
        "generations": str(generations),
        "n": len(scored),
        "mean": {k: mean(s[k] for s in scored) for k in (*COMPONENTS, "total")},
        "share_with_new_proverb": mean(n > 0 for n in n_new),
        "mean_new_proverbs": mean(n_new),
        "new_proverbs_histogram": dict(sorted(Counter(n_new).items())),
        "mean_candidate_hits": mean(s["detail"]["candidate_hits"] for s in scored),
        "share_with_excess": mean(s["detail"]["excess"] > 0 for s in scored),
        "share_with_dumped": mean(s["dumped"] > 0 for s in scored),
        "share_with_repeats": mean(s["detail"]["repeats"] > 0 for s in scored),
        "share_empty": mean(not r["completion"].strip() for r in rows),
        "share_unchanged": mean(r["completion"].strip() == r["source_text"].strip() for r in rows),
        "share_source_meta": mean(meta_reason(r["source_text"]) is not None for r in rows),
        "share_form_flag": {
            flag: mean(bool(s["detail"].get("form_flags", {}).get(flag)) for s in scored)
            for flag in ("duplicate", "repetition", "slash", "unfinished")
        },
        "distinct_proverbs_used": len(used),
        "most_used_proverbs": [
            {"proverb_id": pid, "form": next((p["form"] for s in scored for p in s["proverbs_used"] if p["proverb_id"] == pid), None), "count": n}
            for pid, n in used.most_common(20)
        ],
        "insert": _insert_report(scored, rows),
        "choice": _choice_report(scored),
        "caveat": "These numbers come from the training reward and the find_proverbs in use; "
        "they do not replace human judgement of fit and meaning.",
    }
    report_path = generations.with_name(f"{stem}.report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    meta = run_metadata(config, step="evaluate", inputs={"generations": read_sidecar(generations)})
    write_meta(report_path, meta)
    write_meta(scores_path, meta)
    return report_path


def _read_scores(path: Path) -> dict[str, dict[str, float]]:
    scores = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line:
            row = json.loads(line)
            # Score files from before faithfulness and form were added lack those two keys.
            values = {k: float(row[k]) for k in (*COMPONENTS, "total") if k in row}
            values["new_proverbs"] = float(len(row["detail"]["new_ids"]))
            scores[row["text_id"]] = values
    return scores


def paired_bootstrap(
    baseline: Any, model: Any, *, seed: int, resamples: int, confidence: float
) -> dict[str, float]:
    """Means, their difference and a percentile interval, resampling the same texts for both."""
    import numpy as np

    baseline, model = np.asarray(baseline, dtype=float), np.asarray(model, dtype=float)
    differences = model - baseline
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(resamples, len(differences)))
    means = differences[indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(means, [tail, 100.0 - tail])
    return {
        "baseline_mean": float(baseline.mean()),
        "model_mean": float(model.mean()),
        "difference": float(differences.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def compare(baseline_scores: Path, model_scores: Path, config: dict[str, Any], out: Path | None = None) -> Path:
    """Compare two .scores.jsonl files on exactly the same texts."""
    from spreekwoord.runmeta import run_metadata, write_meta

    baseline_scores, model_scores = Path(baseline_scores), Path(model_scores)
    baseline, model = _read_scores(baseline_scores), _read_scores(model_scores)
    if not baseline or baseline.keys() != model.keys():
        raise ValueError(
            f"the files must cover the same texts: {len(baseline.keys() - model.keys())} only in the "
            f"baseline, {len(model.keys() - baseline.keys())} only in the model"
        )
    settings = config.get("evaluation") or {}
    resamples = int(settings.get("bootstrap_resamples", 10_000))
    confidence = float(settings.get("confidence", 0.95))
    ids = sorted(baseline)
    result = {
        "baseline": str(baseline_scores),
        "model": str(model_scores),
        "n": len(ids),
        "resamples": resamples,
        "confidence": confidence,
        "metrics": {
            metric: paired_bootstrap(
                [baseline[i][metric] for i in ids],
                [model[i][metric] for i in ids],
                seed=config["seed"],
                resamples=resamples,
                confidence=confidence,
            )
            for metric in COMPARED_METRICS
            if all(metric in baseline[i] and metric in model[i] for i in ids)
        },
    }
    output = Path(out) if out else model_scores.with_name(model_scores.name.removesuffix(".scores.jsonl") + ".comparison.json")
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_meta(output, run_metadata(config, step="compare"))
    return output
