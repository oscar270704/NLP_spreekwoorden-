"""Score generations with the reward parts, and compare two models. Runs on CPU."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from spreekwoord.reward import COMPONENTS, RewardSettings, score_completion

COMPARED_METRICS = (*COMPONENTS, "total", "new_proverbs")


def evaluate(generations: Path, config: dict[str, Any]) -> Path:
    from spreekwoord.data import read_lexicon
    from spreekwoord.runmeta import read_sidecar, run_metadata, write_meta
    from spreekwoord.semantic import build_embedder

    generations = Path(generations)
    settings = RewardSettings.from_config(config["reward"])
    rows = [json.loads(line) for line in generations.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError(f"{generations} has no rows")
    paraphrases = {entry["proverb_id"]: entry["paraphrase"] for entry in read_lexicon()}
    embedder = build_embedder(config["embedder"])

    scored = []
    for row in rows:
        result = score_completion(
            row["completion"],
            source_text=row["source_text"],
            candidate_ids=row["candidate_ids"],
            source_proverb_ids=row["source_proverb_ids"],
            settings=settings,
            paraphrases=paraphrases,
            embedder=embedder,
        )
        scored.append({"text_id": row["text_id"], **result})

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
        "distinct_proverbs_used": len(used),
        "most_used_proverbs": used.most_common(20),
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
            values = {k: float(row[k]) for k in (*COMPONENTS, "total")}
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


def compare(baseline_scores: Path, model_scores: Path, config: dict[str, Any]) -> Path:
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
        },
    }
    output = model_scores.with_name(model_scores.name.removesuffix(".scores.jsonl") + ".comparison.json")
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_meta(output, run_metadata(config, step="compare"))
    return output
