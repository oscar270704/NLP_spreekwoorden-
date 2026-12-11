#!/usr/bin/env python3
"""Kies de pilotitems en maak per annotator een leeg annotatieblad.

Wat het doet (alle instellingen in configs/annotation.yaml):
- neemt de vaste lijst pilot.items, in die volgorde, en zoekt per item het proverb_id op in de
  kandidaten (null als het er niet in staat). Zonder lijst trekt het met de seed n_dataset items uit
  de dataset en n_not_included uit de andere kandidaten, zonder exclude_ids, en schudt ze;
- schrijft <interim_dir>/<out_dir>/pilot_items.jsonl (met .meta.yaml: seed, config, git-commit);
- schrijft per annotator pilot_<naam>.xlsx met alleen pilot_id en uitdrukking, en lege kolommen
  type, parafrase en opmerking. Geen voorstellen, zodat niemand ze overneemt.

Opnieuw draaien overschrijft niets zonder --force: ingevulde bladen gaan anders verloren.
Nodig: openpyxl (pip install openpyxl), alleen voor het maken van de bladen.

Gebruik:  python scripts/make_pilot.py
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spreekwoord.paths import load_paths  # noqa: E402
from spreekwoord.runmeta import run_metadata, write_meta  # noqa: E402

CONFIG = ROOT / "configs" / "annotation.yaml"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _key(form: str) -> str:
    s = unicodedata.normalize("NFKD", form.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^\w ]", " ", s)).strip()


def select(cfg: dict, interim: Path) -> list[dict]:
    p = cfg["pilot"]
    in_dataset = {r["proverb_id"] for r in read_jsonl(interim / p["dataset"])}
    candidates = read_jsonl(interim / p["candidates"])
    if p.get("items"):
        by_key = {_key(r["canonical_form"]): r for r in candidates}
        out = []
        for i, form in enumerate(p["items"], 1):
            r = by_key.get(_key(form))
            pid = r["proverb_id"] if r else None
            groep = "dataset" if pid in in_dataset else ("niet opgenomen" if pid else "niet in proverbs.jsonl")
            out.append({"pilot_id": f"P{i:02d}", "proverb_id": pid, "canonical_form": form.strip().rstrip("."),
                        "groep": groep})
        return out
    rng = random.Random(cfg["seed"])
    lines = (interim / p["exclude_ids"]).read_text(encoding="utf-8").splitlines()
    excluded = {ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")}
    dataset = [r for r in candidates if r["proverb_id"] in in_dataset and r["proverb_id"] not in excluded]
    rest = [r for r in candidates if r["proverb_id"] not in in_dataset and r["proverb_id"] not in excluded]
    picked = ([dict(r, groep="dataset") for r in rng.sample(dataset, p["n_dataset"])]
              + [dict(r, groep="niet opgenomen") for r in rng.sample(rest, p["n_not_included"])])
    rng.shuffle(picked)
    return [{"pilot_id": f"P{i:02d}", "proverb_id": r["proverb_id"], "canonical_form": r["canonical_form"],
             "groep": r["groep"]} for i, r in enumerate(picked, 1)]


def write_sheet(path: Path, items: list[dict], annotator: str, name: str, labels: list[str]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    f = "Arial"
    side = Side(style="thin", color="BFBFBF")
    border = Border(left=side, right=side, top=side, bottom=side)
    edit = PatternFill("solid", fgColor="FFF2CC")
    wb = Workbook()
    u = wb.active
    u.title = "Uitleg"
    u.column_dimensions["A"].width = 22
    u.column_dimensions["B"].width = 95
    lines = [
        (f"Pilot – annotator {annotator}: {name}", None), ("", None),
        ("Belangrijk", "Label alleen, zonder te overleggen met je collega. Anders zegt Cohen's kappa niets meer."),
        ("Richtlijnen", "docs/annotatierichtlijnen.md (definities, beslisvolgorde en voorbeelden)."),
        ("Wat je invult", "In het blad 'Annotatie' per rij de gele kolommen: type (keuzelijst), parafrase en eventueel een opmerking."),
        ("type", "spreekwoord | gezegde | zegswijze | geen"),
        ("parafrase", "De figuurlijke betekenis in je eigen woorden, één korte zin. Weet je het niet: schrijf ?"),
        ("opmerking", "Twijfel of uitleg, bv. welke regel je toepaste. Helpt bij de bespreking."), ("", None),
        ("Voorbeeld", None),
        ("uitdrukking", "De handdoek in de ring werpen"),
        ("type", "zegswijze"),
        ("parafrase", "Opgeven."),
        ("opmerking", "werkwoord kan vervoegd worden: hij wierp de handdoek in de ring"), ("", None),
        ("Klaar?", "Bewaar als .xlsx (zelfde naam) en draai daarna: python scripts/agreement.py"),
    ]
    for i, (a, b) in enumerate(lines, 1):
        ca, cb = u.cell(row=i, column=1, value=a), u.cell(row=i, column=2, value=b)
        ca.font = Font(name=f, bold=True, size=14 if i == 1 else (11 if b is None else 10))
        cb.font = Font(name=f)
        cb.alignment = Alignment(wrap_text=True, vertical="top")
        ca.alignment = Alignment(vertical="top")
    ws = wb.create_sheet("Annotatie")
    heads, widths = ["pilot_id", "uitdrukking", "type", "parafrase", "opmerking"], [9, 50, 15, 55, 35]
    ws.append(heads)
    for i, w in enumerate(widths, 1):
        c = ws.cell(row=1, column=i)
        c.font = Font(name=f, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="305496")
        c.border = border
        ws.column_dimensions[c.column_letter].width = w
    for it in items:
        ws.append([it["pilot_id"], it["canonical_form"], None, None, None])
    n = ws.max_row
    for row in ws.iter_rows(min_row=2, max_row=n):
        for c in row:
            c.font, c.border = Font(name=f), border
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if c.column >= 3:
                c.fill = edit
    dv = DataValidation(type="list", formula1='"' + ",".join(labels) + '"', allow_blank=True,
                        error="Kies " + ", ".join(labels) + ".", errorTitle="Type")
    ws.add_data_validation(dv)
    dv.add(f"C2:C{n}")
    ws.freeze_panes = "C2"
    wb.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="bestaande pilotbestanden overschrijven")
    args = ap.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    interim = load_paths()["interim_dir"]
    out = interim / cfg["pilot"]["out_dir"]
    targets = [out / "pilot_items.jsonl"] + [out / f"pilot_{a}.xlsx" for a in cfg["annotators"]]
    if any(t.exists() for t in targets) and not args.force:
        sys.exit("Pilotbestanden bestaan al (misschien al ingevuld). Gebruik --force om ze te overschrijven.")
    out.mkdir(parents=True, exist_ok=True)
    items = select(cfg, interim)
    with targets[0].open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items))
    write_meta(targets[0], run_metadata(cfg, step="make_pilot"))
    for a in cfg["annotators"]:
        write_sheet(out / f"pilot_{a}.xlsx", items, a, cfg.get("annotator_names", {}).get(a, a), cfg["labels"]["type"])
    print(f"{len(items)} pilotitems in {targets[0]}")
    for t in targets[1:]:
        print(f"annotatieblad: {t}")


if __name__ == "__main__":
    main()
