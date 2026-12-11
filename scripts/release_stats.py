#!/usr/bin/env python3
"""Reproduceer de getallen uit de dataset card (release/README.md) uit de bestanden in release/.

Draai eerst scripts/export_release.py. Dit script leest alleen release/ en schrijft niets weg.

Gebruik:  python scripts/release_stats.py
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spreekwoord.annotation import cohen_kappa, percent_agreement, wilson_interval  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "release.yaml").read_text(encoding="utf-8"))
OUT = ROOT / CFG["out_dir"]

# Reden van verwijdering, afgeleid uit de opmerking (eerste passend trefwoord wint).
REDENEN = [
    ("tegenstrijdige betekenissen", ("tegengesteld", "verschillende betekenis")),
    ("te weinig of geen bronnen", ("bron",)),
    ("ironische opmerking", ("iron",)),
    ("alleen een letterlijke betekenis", ("letterlijk",)),
    ("bijbelse verwijzing", ("bijbel",)),
    ("stereotypen of nationalisme", ("stereot", "nationalist")),
]


def read(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pct(k: int, n: int, interval: bool = True) -> str:
    if n == 0:
        return "geen gevallen"
    s = f"{k}/{n} = {100 * k / n:.1f} %"
    if interval:
        lo, hi = wilson_interval(k, n)
        s += f" (95 %-Wilson {100 * lo:.1f}–{100 * hi:.1f} %)"
    return s


def reden(opmerking: str | None) -> str:
    o = (opmerking or "").lower()
    for name, keys in REDENEN:
        if any(k in o for k in keys):
            return name
    return "overig" if o else "geen reden genoteerd"


def main() -> int:
    lex = read("lexicon.jsonl")
    lex_by_id = {r["proverb_id"]: r for r in lex}
    print("## Lexicon")
    print(f"spreekwoorden: {len(lex)}; nagekeken: {sum(r['nagekeken'] for r in lex)}; met '/': {sum('/' in r['canonical_form'] for r in lex)}")

    print("\n## Teksten")
    splits = {name: read(f"teksten/{name}.jsonl") for name in CFG["splits"].values()}
    train_targets = {r["doel_proverb_id"] for r in splits["train"]}
    all_targets, persona = set(), Counter()
    for name, rows in splits.items():
        words = [len(r["text"].split()) for r in rows]
        sentences = Counter(len(re.split(r"(?<=[.!?])\s+", r["text"].strip())) for r in rows)
        targets = {r["doel_proverb_id"] for r in rows}
        all_targets |= targets
        persona.update(r["persona_id"] for r in rows)
        print(f"{name}: {len(rows)} teksten, {len(targets)} doelspreekwoorden (ook in train: {len(targets & train_targets)}), "
              f"woorden {min(words)}–{max(words)} (gem. {statistics.mean(words):.1f}), zinnen {dict(sentences)}")
    print(f"persona's: {dict(persona.most_common())}")
    print(f"doelspreekwoorden met nagekeken parafrase: {sum(lex_by_id[t]['nagekeken'] for t in all_targets)}/{len(all_targets)}")

    print("\n## Pilot")
    pilot = read("annotaties/pilot.jsonl")
    a, b = [r["type_a"] for r in pilot], [r["type_b"] for r in pilot]
    same = sum(x == y for x, y in zip(a, b))
    print(f"type: {same}/{len(pilot)} gelijk, p_o = {percent_agreement(a, b):.3f}, κ = {cohen_kappa(a, b):.3f}")
    m = Counter(r["zelfde_betekenis"] for r in pilot)
    n = sum(m.values())
    print(f"betekenis: {dict(m)}")
    print(f"  deels = 0:   {pct(m['ja'], n)}")
    print(f"  deels = 0,5: {(m['ja'] + 0.5 * m['deels']) / n:.1%}")
    print(f"  deels = 1:   {pct(m['ja'] + m['deels'], n)}")

    print("\n## Onzekere items")
    onz = read("annotaties/onzeker.jsonl")
    print(f"items: {len(onz)}; reden van opname: {dict(Counter(r['reden_opname'] for r in onz))}")
    print(f"status: {dict(Counter(r['status'] for r in onz))}")
    klaar = Counter(r["type_nagekeken"] for r in onz if r["status"] == "klaar")
    print(f"klaar per type: {dict(klaar)}")
    comp = [r for r in onz if r["type_voorstel"] and r["type_nagekeken"]]
    print(f"type behouden: {pct(sum(r['type_voorstel'] == r['type_nagekeken'] for r in comp), len(comp))}")
    rows = [r for r in onz if r["parafrase_aangepast"]]
    for zekerheid in ("zeker", "onzeker", "gok", None):
        group = [r for r in rows if zekerheid is None or r["zekerheid_voorstel"] == zekerheid]
        c = Counter(r["parafrase_aangepast"] for r in group)
        n = len(group)
        label = zekerheid or "totaal"
        print(f"parafrase {label} (n = {n}): behouden {c['nee']}, deels {c['deels']}, herschreven {c['ja']}")
        print(f"  deels = 0: {pct(c['nee'], n)}; deels = 0,5: {(c['nee'] + 0.5 * c['deels']) / n:.1%}; deels = 1: {pct(c['nee'] + c['deels'], n)}")
    removed = Counter(reden(r["opmerking"]) for r in onz if r["status"] == "verwijderen")
    print(f"verwijderd: {sum(removed.values())}; redenen: {dict(removed.most_common())}")

    print("\n## Controle validation-teksten")
    dev = read("annotaties/dev_controle.jsonl")
    nee = [r for r in dev if r["past"] == "nee"]
    print(f"afgewezen: {pct(len(nee), len(dev))}")
    cats = Counter((r["reden_afwijzing"] or "").split("(")[0].strip() for r in nee)
    print(f"redenen: {dict(cats.most_common())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
