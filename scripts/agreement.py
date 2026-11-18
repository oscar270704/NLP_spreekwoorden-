#!/usr/bin/env python3
"""Bereken de overeenstemming tussen twee ingevulde annotatiebladen.

Voor type: Cohen's kappa, het percentage overeenstemming en de kruistabel.

Voor de parafrase werkt kappa niet (vrije tekst, één beoordelaar). Daarom maakt het script de eerste
keer <ronde>_betekenis.xlsx naast blad A: beide parafrases naast elkaar, met per item de keuze
"zelfde betekenis" (ja / deels / nee). Is dat blad volledig ingevuld, dan rapporteert het het aandeel
items met dezelfde betekenis, met een Wilson-betrouwbaarheidsinterval. Het blad maken vraagt openpyxl
(pip install openpyxl); het lezen niet.

Schrijft <outputs_dir>/annotatie/<ronde>_agreement.md met een .meta.yaml (seed, config, git-commit).
Stopt met een duidelijke melding als een blad onvolledig is of een onbekend label bevat.

Gebruik:  python scripts/agreement.py                    (pilot, bladen uit configs/annotation.yaml)
          python scripts/agreement.py --a X.xlsx --b Y.xlsx --ronde dubbel
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spreekwoord.annotation import (cohen_kappa, confusion, expected_agreement,  # noqa: E402
                                    percent_agreement, read_xlsx_rows, wilson_interval)
from spreekwoord.paths import load_paths  # noqa: E402
from spreekwoord.runmeta import run_metadata, write_meta  # noqa: E402

CONFIG = ROOT / "configs" / "annotation.yaml"
MEANING_SHEET = "Betekenis"


def write_meaning_sheet(path: Path, ids: list[str], A: dict, B: dict, names: tuple[str, str],
                        mcfg: dict) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    f, labels = "Arial", mcfg["labels"]
    side = Side(style="thin", color="BFBFBF")
    border = Border(left=side, right=side, top=side, bottom=side)
    wb = Workbook()
    u = wb.active
    u.title = "Uitleg"
    u.column_dimensions["A"].width = 18
    u.column_dimensions["B"].width = 95
    lines = [("Zelfde betekenis?", None), ("", None),
             ("Beoordelaar", mcfg.get("judge", "")),
             ("Wat je doet", "Lees per rij de twee parafrases en kies in de gele kolom of ze dezelfde figuurlijke "
                             "betekenis geven. Het gaat om de betekenis, niet om de woorden."),
             ("ja", "Dezelfde betekenis, ook als de woorden verschillen."),
             ("deels", "Overlappend, maar de ene is ruimer of enger, of mist een belangrijk element."),
             ("nee", "Een andere betekenis, of een van beide is leeg of ?."), ("", None),
             ("Voorbeeld", "Van een mug een olifant maken: 'Overdrijven.' tegenover 'Een klein probleem groot "
                           "maken.'  ->  ja"), ("", None),
             ("Klaar?", "Bewaar als .xlsx (zelfde naam) en draai opnieuw: python scripts/agreement.py")]
    for i, (a, b) in enumerate(lines, 1):
        ca, cb = u.cell(row=i, column=1, value=a), u.cell(row=i, column=2, value=b)
        ca.font = Font(name=f, bold=True, size=14 if i == 1 else 10)
        cb.font = Font(name=f)
        cb.alignment = Alignment(wrap_text=True, vertical="top")
    ws = wb.create_sheet(MEANING_SHEET)
    heads = ["item", "uitdrukking", f"parafrase {names[0]}", f"parafrase {names[1]}", "zelfde betekenis", "opmerking"]
    widths = [8, 38, 45, 45, 16, 30]
    ws.append(heads)
    for i, w in enumerate(widths, 1):
        c = ws.cell(row=1, column=i)
        c.font = Font(name=f, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="305496")
        c.border = border
        ws.column_dimensions[c.column_letter].width = w
    for i in ids:
        ws.append([i, A[i]["uitdrukking"], A[i]["parafrase"], B[i]["parafrase"], None, None])
    n = ws.max_row
    for row in ws.iter_rows(min_row=2, max_row=n):
        for c in row:
            c.font, c.border = Font(name=f), border
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if c.column >= 5:
                c.fill = PatternFill("solid", fgColor="FFF2CC")
    dv = DataValidation(type="list", formula1='"' + ",".join(labels) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"E2:E{n}")
    ws.freeze_panes = "C2"
    wb.save(path)


def meaning_report(path: Path, ids: list[str], A: dict, B: dict, names: tuple[str, str],
                   mcfg: dict) -> tuple[list[str], dict]:
    """Regels voor het rapport en de cijfers voor de .meta.yaml."""
    labels, conf = mcfg["labels"], float(mcfg.get("confidence", 0.95))
    head = ["", "## Betekenis van de parafrases", ""]
    if not path.exists():
        try:
            write_meaning_sheet(path, ids, A, B, names, mcfg)
        except ImportError:
            return head + [f"Nog niet beoordeeld. Het blad `{path.name}` kon niet gemaakt worden: openpyxl "
                           "ontbreekt (pip install openpyxl)."], {"status": "geen blad"}
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        return head + [f"Nog niet beoordeeld. Nieuw blad: `{shown.as_posix()}`. Vul de kolom 'zelfde betekenis' in en "
                       "draai dit script opnieuw."], {"status": "blad gemaakt"}
    rows = {(r.get("item") or "").strip(): r for r in read_xlsx_rows(path, MEANING_SHEET) if r.get("item")}
    problems = []
    if set(rows) != set(ids):
        problems.append(f"het blad heeft niet dezelfde items als de annotatiebladen")
    for i in ids:
        r = rows.get(i, {})
        if (r.get(f"parafrase {names[0]}") or "").strip() != A[i]["parafrase"] or \
                (r.get(f"parafrase {names[1]}") or "").strip() != B[i]["parafrase"]:
            problems.append(f"{i}: een parafrase is veranderd sinds het blad gemaakt werd")
        v = (r.get("zelfde betekenis") or "").strip().lower()
        if v and v not in labels:
            problems.append(f"{i}: onbekend oordeel {v!r}")
    empty = [i for i in ids if not (rows.get(i, {}).get("zelfde betekenis") or "").strip()]
    if problems:
        return head + ["Niet berekend:", ""] + [f"- {p}" for p in problems] + \
            ["", f"Maak het blad opnieuw: verwijder of hernoem `{path.name}` en draai dit script nog eens."], \
            {"status": "fout", "problemen": problems}
    if empty:
        return head + [f"Nog niet volledig beoordeeld: {len(empty)} van {len(ids)} items leeg "
                       f"({', '.join(empty)})."], {"status": "onvolledig", "leeg": empty}
    v = {i: rows[i]["zelfde betekenis"].strip().lower() for i in ids}
    n = len(ids)
    counts = {lab: sum(x == lab for x in v.values()) for lab in labels}
    strict, lenient = counts.get("ja", 0), counts.get("ja", 0) + counts.get("deels", 0)
    (s_lo, s_hi), (l_lo, l_hi) = wilson_interval(strict, n, conf), wilson_interval(lenient, n, conf)
    pct = f"{conf:.0%}"
    lines = head + [f"Beoordeeld door: {mcfg.get('judge', 'onbekend')}. Blad: `{path.name}`.", "",
                    "| oordeel | aantal |", "|---|---|"] + [f"| {lab} | {counts[lab]} |" for lab in labels] + [
        "", f"- Zelfde betekenis (alleen ja): {strict}/{n} = {strict / n:.0%} "
            f"({pct}-Wilson-interval {s_lo:.0%} – {s_hi:.0%})",
        f"- Zelfde betekenis (ja of deels): {lenient}/{n} = {lenient / n:.0%} "
        f"({pct}-Wilson-interval {l_lo:.0%} – {l_hi:.0%})", "",
        "Dit is een proportie, geen kappa: er is één beoordelaar en geen vaste lijst van betekenissen, "
        "dus geen toevalsniveau p_e."]
    other = [i for i in ids if v[i] != "ja"]
    if other:
        lines += ["", f"Items met deels of nee ({len(other)}):", "",
                  f"| item | uitdrukking | {names[0]} | {names[1]} | oordeel | opmerking |", "|---|---|---|---|---|---|"]
        lines += [f"| {i} | {A[i]['uitdrukking']} | {A[i]['parafrase']} | {B[i]['parafrase']} | {v[i]} | "
                  f"{(rows[i].get('opmerking') or '').strip()} |" for i in other]
    stats = {"status": "berekend", "n": n, "aantallen": counts, "confidence": conf,
             "ja": {"k": strict, "p": strict / n, "interval": [s_lo, s_hi]},
             "ja_of_deels": {"k": lenient, "p": lenient / n, "interval": [l_lo, l_hi]}}
    return lines, stats
def load(path: Path, labels: list[str]) -> tuple[dict[str, dict], list[str]]:
    rows = read_xlsx_rows(path, "Annotatie")
    problems, out = [], {}
    for r in rows:
        pid = (r.get("pilot_id") or "").strip()
        if not pid:
            continue
        t = (r.get("type") or "").strip().lower()
        if not t:
            problems.append(f"{path.name} {pid}: type is leeg")
        elif t not in labels:
            problems.append(f"{path.name} {pid}: onbekend type {t!r}")
        out[pid] = {"uitdrukking": r.get("uitdrukking"), "type": t,
                    "parafrase": (r.get("parafrase") or "").strip(), "opmerking": (r.get("opmerking") or "").strip()}
    return out, problems


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    paths = load_paths()
    pilot_dir = paths["interim_dir"] / cfg["pilot"]["out_dir"]
    a_name, b_name = cfg["annotators"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, default=pilot_dir / f"pilot_{a_name}.xlsx")
    ap.add_argument("--b", type=Path, default=pilot_dir / f"pilot_{b_name}.xlsx")
    ap.add_argument("--ronde", default="pilot")
    args = ap.parse_args()
    labels = cfg["labels"]["type"]

    A, pa = load(args.a, labels)
    B, pb = load(args.b, labels)
    problems = pa + pb
    if set(A) != set(B):
        problems.append(f"de bladen hebben niet dezelfde items: alleen in A {sorted(set(A) - set(B))}, "
                        f"alleen in B {sorted(set(B) - set(A))}")
    if problems:
        sys.exit("Niet berekend:\n  " + "\n  ".join(problems))

    ids = sorted(A)
    ta, tb = [A[i]["type"] for i in ids], [B[i]["type"] for i in ids]
    p_o, p_e, kappa = percent_agreement(ta, tb), expected_agreement(ta, tb), cohen_kappa(ta, tb)
    m = confusion(ta, tb, labels)

    names = cfg.get("annotator_names", {})
    lines = [f"# Overeenstemming {args.ronde}: {a_name} en {b_name}", "",
             f"- {a_name}: {names.get(a_name, a_name)}", f"- {b_name}: {names.get(b_name, b_name)}", "",
             f"{len(ids)} items. Bladen: `{args.a.name}` en `{args.b.name}`.", "",
             "## Type", "",
             f"- Geobserveerde overeenstemming p_o = {p_o:.3f} ({sum(x == y for x, y in zip(ta, tb))}/{len(ids)})",
             f"- Verwachte overeenstemming door toeval p_e = {p_e:.3f}",
             ("- Cohen's kappa = (p_o − p_e) / (1 − p_e) = " + (f"{kappa:.3f}" if kappa is not None
              else "niet gedefinieerd (p_e = 1: allebei overal hetzelfde label)")), "",
             f"Kruistabel (rij = {a_name}, kolom = {b_name}):", "",
             "| | " + " | ".join(labels) + " | totaal |", "|---" * (len(labels) + 2) + "|"]
    for lab, row in zip(labels, m):
        lines.append(f"| **{lab}** | " + " | ".join(map(str, row)) + f" | {sum(row)} |")
    lines.append("| totaal | " + " | ".join(str(sum(r[j] for r in m)) for j in range(len(labels))) + f" | {len(ids)} |")
    diff = [i for i in ids if A[i]["type"] != B[i]["type"]]
    lines += ["", f"## Verschillen in type ({len(diff)})", ""]
    if diff:
        lines += [f"| item | uitdrukking | {a_name} | {b_name} | opmerking {a_name} | opmerking {b_name} |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {i} | {A[i]['uitdrukking']} | {A[i]['type']} | {B[i]['type']} | {A[i]['opmerking']} | "
                  f"{B[i]['opmerking']} |" for i in diff]
    else:
        lines.append("Geen.")
    mcfg = cfg.get("meaning", {"labels": ["ja", "deels", "nee"]})
    mlines, mstats = meaning_report(args.a.parent / f"{args.ronde}_betekenis.xlsx", ids, A, B,
                                    (a_name, b_name), mcfg)
    lines += mlines

    out = paths["outputs_dir"] / "annotatie" / f"{args.ronde}_agreement.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_meta(out, run_metadata(cfg, step="agreement", ronde=args.ronde, kappa_type=kappa,
                                 p_o=p_o, p_e=p_e, n=len(ids), bladen=[str(args.a), str(args.b)], annotators=names,
                                 betekenis=mstats))
    k = f"{kappa:.3f}" if kappa is not None else "niet gedefinieerd"
    b = (f"zelfde betekenis {mstats['ja']['k']}/{mstats['n']} (ja), {mstats['ja_of_deels']['k']}/{mstats['n']} "
         f"(ja of deels)" if mstats["status"] == "berekend" else f"betekenis: {mstats['status']}")
    print(f"kappa(type) = {k}; overeenstemming {p_o:.0%}; {len(diff)} verschillen; {b}. Rapport: {out}")


if __name__ == "__main__":
    main()
