"""Overeenstemming tussen twee annotatoren (Cohen's kappa) en het inlezen van annotatiebladen.

Geen extra afhankelijkheden: .xlsx wordt met de standaardbibliotheek gelezen, zodat dit ook werkt in
een omgeving zonder openpyxl.
"""
from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Sequence

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
       "rel": "http://schemas.openxmlformats.org/package/2006/relationships"}


def percent_agreement(a: Sequence[str], b: Sequence[str]) -> float:
    """p_o: het aandeel items waarop beide annotatoren hetzelfde label gaven."""
    _check(a, b)
    return sum(x == y for x, y in zip(a, b)) / len(a)


def expected_agreement(a: Sequence[str], b: Sequence[str]) -> float:
    """p_e: de overeenstemming die je door toeval verwacht, sum_k (n_A,k / N) * (n_B,k / N)."""
    _check(a, b)
    n = len(a)
    ca, cb = Counter(a), Counter(b)
    return sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """kappa = (p_o - p_e) / (1 - p_e). None als p_e = 1 (beiden gaven overal hetzelfde ene label):
    dan is kappa niet gedefinieerd."""
    p_o, p_e = percent_agreement(a, b), expected_agreement(a, b)
    if p_e == 1:
        return None
    return (p_o - p_e) / (1 - p_e)


def confusion(a: Sequence[str], b: Sequence[str], labels: Sequence[str]) -> list[list[int]]:
    """Rij = label van A, kolom = label van B."""
    _check(a, b)
    idx = {lab: i for i, lab in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for x, y in zip(a, b):
        m[idx[x]][idx[y]] += 1
    return m


def _check(a: Sequence[str], b: Sequence[str]) -> None:
    if len(a) != len(b) or not a:
        raise ValueError("beide reeksen moeten even lang en niet leeg zijn")


def read_xlsx_rows(path: str | Path, sheet: str) -> list[dict[str, str | None]]:
    """Lees een blad als lijst van dicts (eerste rij = kolomnamen). Waarden komen terug als tekst."""
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = None
        for s in wb.find("m:sheets", _NS):
            if s.get("name") == sheet:
                rid = s.get(f"{{{_NS['r']}}}id")
                target = next(r.get("Target") for r in rels if r.get("Id") == rid)
        if target is None:
            raise ValueError(f"{path}: geen blad met de naam {sheet!r}")
        target = target.lstrip("/")
        target = target if target.startswith("xl/") else "xl/" + target
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
        grid: dict[int, dict[int, str]] = {}
        for c in ET.fromstring(z.read(target)).iter(f"{{{_NS['m']}}}c"):
            col, row = _cell_ref(c.get("r"))
            t, v = c.get("t"), c.find("m:v", _NS)
            if t == "s" and v is not None:
                val = shared[int(v.text)]
            elif t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter(f"{{{_NS['m']}}}t"))
            else:
                val = v.text if v is not None else None
            if val is not None:
                grid.setdefault(row, {})[col] = val
    if not grid:
        return []
    header_row = min(grid)
    header = grid[header_row]
    out = []
    for r in sorted(k for k in grid if k > header_row):
        out.append({name: (grid[r].get(col) or None) for col, name in header.items()})
    return out


def _cell_ref(ref: str) -> tuple[int, int]:
    m = re.fullmatch(r"([A-Z]+)(\d+)", ref)
    letters, row = m.group(1), int(m.group(2))
    col = 0
    for ch in letters:
        col = col * 26 + ord(ch) - 64
    return col, row



def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson-betrouwbaarheidsinterval voor een proportie k/n.

    Met p = k/n en z het (1 + confidence)/2-kwantiel van de standaardnormale verdeling:
        midden = (p + z²/2n) / (1 + z²/n)
        breedte = z / (1 + z²/n) · sqrt(p(1 − p)/n + z²/4n²)
    Beter dan p ± z·sqrt(p(1 − p)/n) bij kleine n of p dicht bij 0 of 1: blijft binnen [0, 1].
    """
    from math import sqrt
    from statistics import NormalDist

    if n <= 0 or not 0 <= k <= n:
        raise ValueError("verwacht 0 <= k <= n en n > 0")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z / denom * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)
