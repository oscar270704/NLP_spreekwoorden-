"""Calibrate the moral rule of reward mode choice against your own judgement (dev only).

The rule replaces the last sentence when it is the moral: the sentence that already says what the
proverb says. On dev the reward embedder (MiniLM) found the last sentence most similar for only 40%
of the best-fitting candidates, with a median similarity of 0.25, so the threshold cannot be chosen
from the numbers alone.

    run.py moral-sheet --split dev --n 30      blind sheet: per text the last sentence and the proverb
    (fill in the column `moraal` with ja or nee)
    run.py moral-check --sheet <folder>        agreement of each embedder and threshold with your answers

The sheet shows no scores; they are in key.json next to it. Nothing is written to data/gold.
"""
from __future__ import annotations

import csv
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

DELIMITER = ";"
THRESHOLDS = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)
INSTRUCTIONS = """# Moraal-ijking

Per rij: een tekst, de laatste zin ervan en een spreekwoord met zijn betekenis.

Vul in de kolom `moraal` **ja** in als de laatste zin al (ongeveer) zegt wat het spreekwoord zegt,
zodat het spreekwoord die zin kan vervangen zonder dat er iets verloren gaat. Anders **nee**.

Kijk alleen naar de betekenis, niet of het spreekwoord goed bij de tekst past. Laat een rij leeg als je
het echt niet weet; lege rijen tellen niet mee.
"""


class PrefixedEmbedder:
    """Puts a prefix before every text, for search models such as multilingual-e5 ("query: ")."""

    def __init__(self, embedder: Any, prefix: str) -> None:
        self._embedder, self._prefix = embedder, prefix

    def encode(self, texts: Sequence[str]):
        return self._embedder.encode([self._prefix + t for t in texts])


def moral_embedder(config: Mapping[str, Any], which: str, device: str | None = None):
    """`reward`: config["embedder"]. `retrieval`: the retrieval search model (e5), with its query
    prefix on both sides, since the paraphrase and the sentence are compared as equals. `device`
    overrides the embedder's device (cpu keeps the GPU free for training)."""
    from spreekwoord.semantic import build_embedder

    def settings(section):
        return {**section, "device": device} if device else section

    if which == "reward":
        return build_embedder(settings(config["embedder"]))
    if which == "retrieval":
        retrieval = config.get("retrieval") or {}
        if not retrieval.get("embedder"):
            raise ValueError("place.embedder 'retrieval' needs retrieval.embedder in the config")
        return PrefixedEmbedder(build_embedder(settings(retrieval["embedder"])), str(retrieval.get("query_prefix") or ""))
    raise ValueError(f"place.embedder must be 'reward' or 'retrieval', got {which!r}")


def _embedders(config: Mapping[str, Any]) -> dict[str, Any]:
    found = {"reward": moral_embedder(config, "reward")}
    if (config.get("retrieval") or {}).get("embedder"):
        found["retrieval"] = moral_embedder(config, "retrieval")
    return found


def moral_sheet(config: Mapping[str, Any], split: str = "dev", *, n: int = 30, out: Path | None = None) -> Path:
    from spreekwoord.choice import moral_check
    from spreekwoord.insertion import sentences
    from spreekwoord.judge import FitTable, table_path
    from spreekwoord.lexicon_filter import display_form
    from spreekwoord.paths import load_paths
    from spreekwoord.runmeta import run_metadata, write_meta
    from spreekwoord.training import build_dataset

    if split == "test":
        raise PermissionError("the moral calibration is tuning: dev only")
    fit_table = FitTable.load(table_path(config))
    examples = list(build_dataset(dict(config), split))
    random.Random(config["seed"]).shuffle(examples)
    embedders = _embedders(config)
    from spreekwoord.data import read_lexicon

    entries = {e["proverb_id"]: e for e in read_lexicon()}
    items, key = [], []
    for example in examples:
        source = example["source_text"]
        judged = {pid: fit_table.get(source, pid) for pid in example["candidate_ids"]}
        judged = {pid: j for pid, j in judged.items() if j is not None}
        if not judged:
            continue
        pid = max(judged, key=judged.get)
        paraphrase = entries[pid]["paraphrase"]
        checks = {name: moral_check(source, paraphrase, emb, 0.0) for name, emb in embedders.items()}
        items.append({"nr": len(items) + 1, "tekst": source, "laatste_zin": sentences(source)[-1],
                      "spreekwoord": display_form(entries[pid]["canonical_form"]), "betekenis": paraphrase, "moraal": ""})
        key.append({"nr": len(key) + 1, "text_id": example["text_id"], "proverb_id": pid,
                    **{f"{name}_similarity": c["similarity"] for name, c in checks.items()},
                    **{f"{name}_most_similar": c["last_is_most_similar"] for name, c in checks.items()}})
        if len(items) == n:
            break
    out_dir = Path(out) if out else load_paths()["outputs_dir"] / "validation" / f"moraal-{split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = out_dir / "moraal.csv"
    if sheet.exists():
        raise FileExistsError(f"{sheet} exists; it may hold your answers. Move it away or pass --out")
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(items[0]), delimiter=DELIMITER)
        writer.writeheader()
        writer.writerows(items)
    (out_dir / "key.json").write_text(json.dumps(key, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "INSTRUCTIES.md").write_text(INSTRUCTIONS, encoding="utf-8")
    write_meta(sheet, run_metadata(dict(config), step="moral-sheet", split=split, n=len(items),
                                   embedders=sorted(embedders)))
    return sheet


def read_answers(path: Path) -> dict[int, bool]:
    text = Path(path).read_text(encoding="utf-8-sig")
    first = text.split("\n", 1)[0]
    delimiter = ";" if first.count(";") >= first.count(",") else ","
    answers = {}
    for line, row in enumerate(csv.DictReader(text.splitlines(), delimiter=delimiter), start=2):
        value = (row.get("moraal") or "").strip().lower()
        if not value:
            continue
        if value not in ("ja", "nee", "j", "n"):
            raise ValueError(f"{path}, regel {line}: moraal moet ja of nee zijn, niet {value!r}")
        answers[int(row["nr"])] = value.startswith("j")
    return answers


def agreement(truth: Sequence[bool], predicted: Sequence[bool]) -> dict[str, float | None]:
    pairs = list(zip(truth, predicted, strict=True))
    tp = sum(t and p for t, p in pairs)
    fp = sum(p and not t for t, p in pairs)
    fn = sum(t and not p for t, p in pairs)
    return {
        "accuracy": sum(t == p for t, p in pairs) / len(pairs),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "share_predicted": sum(predicted) / len(pairs),
    }


def moral_check_sheet(sheet_dir: Path, *, out: Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Compare every rule (embedder x threshold, with and without "most similar", and "always
    moral") with the answers in moraal.csv."""
    sheet_dir = Path(sheet_dir)
    answers = read_answers(sheet_dir / "moraal.csv")
    key = {row["nr"]: row for row in json.loads((sheet_dir / "key.json").read_text(encoding="utf-8"))}
    nrs = sorted(nr for nr in answers if nr in key)
    if len(nrs) < 10:
        raise ValueError(f"only {len(nrs)} rows answered; fill in at least 10")
    truth = [answers[nr] for nr in nrs]
    rules = {"altijd moraal": [True] * len(nrs), "nooit moraal": [False] * len(nrs)}
    embedders = sorted({k.removesuffix("_similarity") for row in key.values() for k in row if k.endswith("_similarity")})
    for name in embedders:
        for most in (True, False):
            for t in THRESHOLDS:
                rules[f"{name}, drempel {t}{', meest gelijkend' if most else ''}"] = [
                    (key[nr][f"{name}_similarity"] or 0.0) >= t and (bool(key[nr][f"{name}_most_similar"]) or not most)
                    for nr in nrs
                ]
    results = {rule: agreement(truth, predicted) for rule, predicted in rules.items()}
    ranked = sorted(results.items(), key=lambda item: -item[1]["accuracy"])
    report = {"n": len(nrs), "share_moral_by_you": sum(truth) / len(truth), "rules": dict(ranked),
              "note": "Tuned on dev answers by one person; state this with any result."}
    output = Path(out) if out else sheet_dir / "moraal-check.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return output, report
