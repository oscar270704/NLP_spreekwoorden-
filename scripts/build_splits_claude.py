#!/usr/bin/env python3
"""Maak de splits train/dev/test uit de teksten die Claude schreef.

Wat het doet (instellingen in configs/texts_claude.yaml):
- leest de pool (data/interim/teksten_claude/pool.jsonl) en controleert elke tekst: 4 of 5 zinnen,
  een bekende persona, een proverb_id uit het lexicon, geen dubbele teksten;
- schudt de pool met de seed en neemt counts.train + counts.dev + counts.test teksten;
- schrijft per split het bestand uit configs/paths.yaml in het formaat van docs/interface.md
  (text_id, text, persona_id, topic, split), met een .meta.yaml;
- schrijft per split <split>_doelen.jsonl naast de splits: text_id -> proverb_id van het
  spreekwoord waarrond de tekst geschreven is. Lees test_doelen.jsonl niet tijdens het tunen (regel 4).

Bestaande splits overschrijft het alleen met --overwrite.

Gebruik:  python scripts/build_splits_claude.py [--overwrite]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spreekwoord.paths import load_paths  # noqa: E402
from spreekwoord.runmeta import run_metadata, write_meta  # noqa: E402
from spreekwoord.schema import validate_split_row  # noqa: E402

CONFIG = ROOT / "configs" / "texts_claude.yaml"
PERSONAS = {
    "student", "ouder", "verpleegkundige", "ondernemer",
    "gepensioneerde", "leerkracht", "bouwvakker", "kantoormedewerker",
}
ORDER = ("train", "dev", "test")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def sentence_count(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


def check_pool(pool: list[dict], lexicon_ids: set[str], cfg: dict) -> list[str]:
    lo, hi = cfg["sentences"]
    wlo, whi = cfg["words"]
    problems, seen = [], set()
    for i, r in enumerate(pool, 1):
        n, w = sentence_count(r["text"]), len(r["text"].split())
        if not lo <= n <= hi:
            problems.append(f"regel {i}: {n} zinnen")
        if not wlo <= w <= whi:
            problems.append(f"regel {i}: {w} woorden")
        if r["persona_id"] not in PERSONAS:
            problems.append(f"regel {i}: onbekende persona {r['persona_id']!r}")
        if r["proverb_id"] not in lexicon_ids:
            problems.append(f"regel {i}: {r['proverb_id']} staat niet in het lexicon")
        if r["text"] in seen:
            problems.append(f"regel {i}: dubbele tekst")
        seen.add(r["text"])
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    paths = load_paths()
    pool_path = ROOT / cfg["pool"]
    pool = read_jsonl(pool_path)
    lexicon_ids = {r["proverb_id"] for r in read_jsonl(paths["lexicon"])}

    problems = check_pool(pool, lexicon_ids, cfg)
    if problems:
        print("De pool heeft fouten:\n  " + "\n  ".join(problems[:30]), file=sys.stderr)
        return 1

    counts = cfg["counts"]
    need = sum(counts[s] for s in ORDER)
    if len(pool) < need:
        print(f"De pool heeft {len(pool)} teksten, nodig: {need}", file=sys.stderr)
        return 1

    outs = {s: paths[f"split_{s}"] for s in ORDER}
    existing = [str(p) for p in outs.values() if p.exists()]
    if existing and not args.overwrite:
        print("Bestaat al (gebruik --overwrite): " + ", ".join(existing), file=sys.stderr)
        return 1

    rng = random.Random(cfg["seed"])
    order = list(range(len(pool)))
    rng.shuffle(order)
    chosen = order[:need]

    start = 0
    for split in ORDER:
        idx = chosen[start : start + counts[split]]
        start += counts[split]
        rows, targets = [], []
        for k, i in enumerate(idx):
            src = pool[i]
            text_id = f"{split}-{k:05d}"
            row = {
                "text_id": text_id,
                "text": src["text"],
                "persona_id": src["persona_id"],
                "topic": src["topic"],
                "split": split,
            }
            validate_split_row(row)
            rows.append(row)
            targets.append({"text_id": text_id, "proverb_id": src["proverb_id"]})
        meta = run_metadata(
            cfg, step="build_splits_claude", split=split, n=len(rows),
            pool=str(cfg["pool"]), pool_size=len(pool),
            pool_index=[int(i) for i in idx],
        )
        write_jsonl(outs[split], rows)
        write_meta(outs[split], meta)
        tpath = outs[split].with_name(f"{split}_doelen.jsonl")
        write_jsonl(tpath, targets)
        write_meta(tpath, {**meta, "step": "build_splits_claude (doelen)"})
        n_prov = len({t["proverb_id"] for t in targets})
        print(f"{split}: {len(rows)} teksten, {n_prov} verschillende doelspreekwoorden -> {outs[split]}")
    print(f"{len(pool) - need} teksten uit de pool niet gebruikt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
