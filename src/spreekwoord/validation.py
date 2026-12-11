"""Metric validation: blind rating sheets, and the reward compared with human ratings.

`make_sheets` samples outputs from several generations files (the baseline and each training seed),
stratified by reward, and writes one blind sheet per rater plus a separate key. Raters see only the
source and the rewrite, never the model, seed or reward. `analyse` reads the filled sheets back.
"""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

SCALES = ("betekenis", "passendheid", "natuurlijkheid", "totaal")
# Reward component compared with each human scale.
PAIRS = {"totaal": "total", "betekenis": "meaning", "passendheid": "fit", "natuurlijkheid": "integration"}
NOT_APPLICABLE = {"", "nvt", "n.v.t.", "-"}
DELIMITER = ";"  # what Excel expects with Dutch or Belgian regional settings

INSTRUCTIONS = """# Beoordelingsinstructies

Je ziet telkens een brontekst en een herschrijving. Je weet niet welk model de herschrijving maakte.
Beoordeel elke herschrijving zelfstandig, zonder overleg met de andere beoordelaar. Geef elk cijfer
als een geheel getal van 1 tot 5.

| Kolom | 1 | 3 | 5 |
|---|---|---|---|
| betekenis | De boodschap van de brontekst is verloren of omgedraaid | Deels behouden, iets weg of veranderd | Dezelfde boodschap, niets belangrijks weg |
| passendheid | Spreekwoorden passen helemaal niet bij de situatie | Passen half, of maar één van de twee past | Elk spreekwoord past precies bij wat er gebeurt |
| natuurlijkheid | Spreekwoorden los geplakt, of gebrekkig Nederlands | Leesbaar maar stroef | Vloeiend Nederlands, spreekwoorden goed in de zin verwerkt |
| totaal | Slechte herschrijving | Bruikbaar maar met duidelijke fouten | Zo zou een goede schrijver het doen |

Staat er geen enkel spreekwoord of gezegde in de herschrijving, vul dan bij passendheid `nvt` in.
Gebruik `opmerking` voor alles wat opvalt. Verander de kolom item_id niet, en sla het bestand op als
CSV met puntkomma's.
"""


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _source_label(path: Path) -> str:
    """'<run_name>/<generations folder>', e.g. 'qwen2.5-1.5b-grpo-v7-seed14/generations-adapter'."""
    return f"{path.parent.parent.name}/{path.parent.name}"


def _scores_path(generations: Path) -> Path:
    return generations.with_name(generations.name.removesuffix(".jsonl") + ".scores.jsonl")


def make_sheets(
    generations: list[str | Path],
    out_dir: str | Path,
    *,
    raters: list[str],
    per_source: int,
    seed: int,
    good_reward: float,
) -> Path:
    if len(raters) < 2:
        raise ValueError("give at least two raters, so their agreement can be measured")
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty; sheets are made once, before anyone rates")
    rng = random.Random(seed)

    pools = []
    for path in map(Path, generations):
        scores_path = _scores_path(path)
        if not scores_path.exists():
            raise FileNotFoundError(f"{scores_path} is missing; run `run.py evaluate` on {path} first")
        scores = {row["text_id"]: row for row in _read_jsonl(scores_path)}
        rows = [r for r in _read_jsonl(path) if r["text_id"] in scores]
        pools.append((path, rows, scores))
    if len({_source_label(p) for p, _, _ in pools}) != len(pools):
        raise ValueError("two generations files share a run and folder name; they cannot be told apart")

    # Each text is rated at most once, so a rater never compares two models on the same text.
    order = sorted({r["text_id"] for _, rows, _ in pools for r in rows})
    rng.shuffle(order)
    free = set(order)
    items = []
    for path, rows, scores in pools:
        # Spread the picks over low, middle and high reward, so the comparison covers the whole range.
        ranked = sorted(rows, key=lambda r: (scores[r["text_id"]]["total"], r["text_id"]))
        bands = [ranked[i * len(ranked) // 3 : (i + 1) * len(ranked) // 3] for i in range(3)]
        picked: list[dict] = []
        for band in bands:
            band = band[:]
            rng.shuffle(band)
            want = per_source // 3 + (1 if len(picked) < per_source % 3 else 0)
            for row in band:
                if want == 0:
                    break
                if row["text_id"] in free:
                    free.discard(row["text_id"])
                    picked.append(row)
                    want -= 1
        if len(picked) < per_source:
            raise ValueError(f"{path}: only {len(picked)} unused texts for {per_source} items; lower --per-source")
        for row in picked:
            score = scores[row["text_id"]]
            items.append(
                {
                    "source": _source_label(path),
                    "generations": str(path),
                    "text_id": row["text_id"],
                    "source_text": row["source_text"],
                    "completion": row["completion"],
                    "reward": {
                        k: score[k]
                        for k in ("total", "meaning", "faithfulness", "fit", "integration", "coverage", "proverbs", "form")
                        if k in score
                    },
                    "new_proverbs": len(score["detail"]["new_ids"]),
                }
            )
    rng.shuffle(items)
    for number, item in enumerate(items, start=1):
        item["item_id"] = f"i{number:03d}"

    out_dir.mkdir(parents=True)
    key = {
        "seed": seed,
        "per_source": per_source,
        "raters": raters,
        "good_reward": good_reward,  # fixed before rating, so the precision check is not tuned afterwards
        "sources": [_source_label(p) for p, _, _ in pools],
        "items": items,
    }
    (out_dir / "key.json").write_text(json.dumps(key, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "INSTRUCTIES.md").write_text(INSTRUCTIONS, encoding="utf-8")
    for rater in raters:
        shuffled = items[:]
        random.Random(f"{seed}-{rater}").shuffle(shuffled)  # a different order per rater
        with (out_dir / f"beoordeling_{rater}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle, delimiter=DELIMITER)
            writer.writerow(["item_id", "brontekst", "herschrijving", *SCALES, "opmerking"])
            for item in shuffled:
                writer.writerow([item["item_id"], item["source_text"], item["completion"], "", "", "", "", ""])
    return out_dir


def read_ratings(path: str | Path, item_ids: set[str]) -> dict[str, dict[str, int | None]]:
    text = Path(path).read_text(encoding="utf-8-sig")
    delimiter = ";" if text.split("\n", 1)[0].count(";") >= text.split("\n", 1)[0].count(",") else ","
    ratings: dict[str, dict[str, int | None]] = {}
    problems = []
    for line, row in enumerate(csv.DictReader(text.splitlines(), delimiter=delimiter), start=2):
        item_id = (row.get("item_id") or "").strip()
        if item_id not in item_ids:
            problems.append(f"line {line}: unknown item_id {item_id!r}")
            continue
        values: dict[str, int | None] = {}
        for scale in SCALES:
            raw = (row.get(scale) or "").strip().lower()
            if scale == "passendheid" and raw in NOT_APPLICABLE:
                values[scale] = None
            elif raw in {"1", "2", "3", "4", "5"}:
                values[scale] = int(raw)
            else:
                problems.append(f"line {line} ({item_id}): {scale} must be 1-5, got {raw!r}")
        ratings[item_id] = values
    missing = item_ids - ratings.keys()
    if missing:
        problems.append(f"{len(missing)} items not rated, e.g. {sorted(missing)[:3]}")
    if problems:
        raise ValueError(f"{path}:\n- " + "\n- ".join(problems[:20]))
    return ratings


def _spearman(x, y) -> float:
    from scipy.stats import spearmanr

    if len(set(map(float, x))) < 2 or len(set(map(float, y))) < 2:
        return float("nan")  # no ranking when every value is the same
    value = spearmanr(x, y).statistic
    return float(value) if value == value else float("nan")


def _bootstrap(values_x, values_y, statistic, *, seed: int, resamples: int) -> tuple[float, float]:
    import numpy as np

    x, y = np.asarray(values_x, dtype=float), np.asarray(values_y, dtype=float)
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(resamples):
        index = rng.integers(0, len(x), len(x))
        value = statistic(x[index], y[index])
        if value == value:
            results.append(value)
    low, high = np.percentile(results, [2.5, 97.5]) if results else (float("nan"), float("nan"))
    return float(low), float(high)


def _correlation(xs, ys, seed, resamples):
    if len(xs) < 5:
        return {"n": len(xs), "spearman": None, "ci_low": None, "ci_high": None}
    low, high = _bootstrap(xs, ys, _spearman, seed=seed, resamples=resamples)
    return {"n": len(xs), "spearman": _spearman(xs, ys), "ci_low": low, "ci_high": high}


def _mean_ci(values, seed, resamples):
    import numpy as np

    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (resamples, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"n": len(values), "mean": float(values.mean()), "ci_low": float(low), "ci_high": float(high)}


def analyse(sheet_dir: str | Path, ratings: dict[str, str | Path], *, resamples: int = 10_000) -> Path:
    from sklearn.metrics import cohen_kappa_score

    sheet_dir = Path(sheet_dir)
    key = json.loads((sheet_dir / "key.json").read_text(encoding="utf-8"))
    items = {item["item_id"]: item for item in key["items"]}
    by_rater = {rater: read_ratings(path, set(items)) for rater, path in ratings.items()}
    seed = key["seed"]

    def human(item_id: str, scale: str) -> float | None:
        values = [r[item_id][scale] for r in by_rater.values() if r[item_id][scale] is not None]
        return mean(values) if values else None

    correlations = {}
    pairs_to_check = dict(PAIRS)
    if any("faithfulness" in item["reward"] for item in items.values()):
        pairs_to_check["betekenis (faithfulness)"] = "faithfulness"
    for scale, component in pairs_to_check.items():
        scale = scale.split(" ")[0]
        pairs = [
            (items[i]["reward"][component], human(i, scale))
            for i in items
            if component in items[i]["reward"] and human(i, scale) is not None
            and not (scale == "passendheid" and items[i]["new_proverbs"] == 0)
        ]
        correlations[f"{component} vs {scale}"] = _correlation(
            [p[0] for p in pairs], [p[1] for p in pairs], seed, resamples
        )

    agreement = {}
    names = list(by_rater)
    first, second = by_rater[names[0]], by_rater[names[1]]
    for scale in SCALES:
        both = [(first[i][scale], second[i][scale]) for i in items if first[i][scale] is not None and second[i][scale] is not None]
        if both:
            a, b = zip(*both)
            agreement[scale] = {
                "n": len(both),
                "quadratic_weighted_kappa": float(cohen_kappa_score(a, b, weights="quadratic", labels=[1, 2, 3, 4, 5])),
                "exact_agreement": mean(x == y for x, y in both),
                "within_one": mean(abs(x - y) <= 1 for x, y in both),
            }

    per_source = {}
    for source in key["sources"]:
        ids = [i for i in items if items[i]["source"] == source]
        per_source[source] = {
            scale: _mean_ci([human(i, scale) for i in ids if human(i, scale) is not None], seed, resamples)
            for scale in SCALES
            if any(human(i, scale) is not None for i in ids)
        }
        per_source[source]["reward_total"] = _mean_ci([items[i]["reward"]["total"] for i in ids], seed, resamples)

    above = [i for i in items if items[i]["reward"]["total"] >= key["good_reward"]]
    precision = {
        "threshold": key["good_reward"],
        "n_above": len(above),
        "share_rated_4_or_more": mean(human(i, "totaal") >= 4 for i in above) if above else None,
    }

    from scipy.stats import rankdata

    ids = sorted(items)
    reward_rank = rankdata([items[i]["reward"]["total"] for i in ids]) / len(ids)
    human_rank = rankdata([human(i, "totaal") for i in ids]) / len(ids)
    gaps = sorted(zip(ids, reward_rank - human_rank), key=lambda pair: -abs(pair[1]))[:10]
    disagreements = [
        {
            "item_id": i,
            "source": items[i]["source"],
            "reward_total": items[i]["reward"]["total"],
            "human_totaal": human(i, "totaal"),
            "kind": "reward too high" if gap > 0 else "reward too low",
            "completion": items[i]["completion"],
        }
        for i, gap in gaps
    ]

    report = {
        "n_items": len(items),
        "raters": names,
        "correlations": correlations,
        "rater_agreement": agreement,
        "per_source": per_source,
        "precision": precision,
        "largest_disagreements": disagreements,
        "note": "Human scores are the mean over raters. Each text is rated once, for one model.",
    }
    output = sheet_dir / "metric_validation.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return output


def seeds_summary(comparisons: list[str | Path], output: str | Path) -> Path:
    """Spread over training seeds of each model-minus-baseline difference from `run.py compare`."""
    from statistics import stdev

    loaded = [json.loads(Path(p).read_text(encoding="utf-8")) for p in comparisons]
    if len(loaded) < 3:
        raise ValueError("the project asks for at least 3 seeds")
    if len({c["n"] for c in loaded}) != 1:
        raise ValueError("the comparisons cover different numbers of texts; use the same test set")
    summary = {"runs": [str(p) for p in comparisons], "n_texts": loaded[0]["n"], "metrics": {}}
    for metric in loaded[0]["metrics"]:
        differences = [c["metrics"][metric]["difference"] for c in loaded]
        summary["metrics"][metric] = {
            "per_seed": differences,
            "mean": mean(differences),
            "sd": stdev(differences),
            "min": min(differences),
            "max": max(differences),
            "all_seeds_beat_baseline": all(d > 0 for d in differences),
        }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return output
