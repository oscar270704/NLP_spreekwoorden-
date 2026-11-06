#!/usr/bin/env python3
"""Maak het annotatiebestand data/interim/proverbs.jsonl uit de woorden.org-cache.

Leest alleen de pagina's die al in data/raw/woorden_org/ staan: er gaat geen enkel
verzoek naar woorden.org. De uitleg van de site wordt niet overgenomen, en
dialectgezegden worden weggelaten.

Eén regel per vorm, met precies vijf velden:
    {"proverb_id": "p0001", "canonical_form": "Gedane zaken nemen geen keer",
     "paraphrase": null, "type": null,
     "source": "woorden.org (https://www.woorden.org/spreekwoord.php?woord=de&page=0)"}

paraphrase en type vullen jullie zelf in; type is een van
spreekwoord | gezegde | uitdrukking | geen. De licentie staat niet per regel maar in het
zijbestand proverbs.jsonl.meta.yaml (zoals docs/interface.md voorschrijft voor
datafiles buiten het lexicon; CLAUDE.md-regel 5).

Opnieuw draaien is veilig: bestaande regels (met hun id en annotaties) blijven
ongewijzigd, nieuwe vormen komen achteraan met het volgende vrije id. Vormen die
waarschijnlijk een volledige zin zijn, krijgen de laagste id's.

Gebruik (PyCharm: rechtermuisklik > Run):
    python scripts/build_annotation_jsonl.py
"""
from __future__ import annotations

import json
import re
import sys
import urllib.parse
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
try:
    from spreekwoord.paths import load_paths
except ImportError:  # pakket niet geïnstalleerd in de venv: rechtstreeks uit src/ laden
    sys.path.insert(0, str(SCRIPTS.parent / "src"))
    from spreekwoord.paths import load_paths

from scrape_woorden_org import SEARCH, normalise_key, parse_page  # noqa: E402

FIELDS = ("proverb_id", "canonical_form", "paraphrase", "type", "source")
META = """source: woorden.org (https://www.woorden.org/spreekwoord.php), opgehaald met scripts/scrape_woorden_org.py
licence: >-
  woorden.org heeft geen open licentie (alle rechten voorbehouden). Enkel de
  spreekwoordvormen zijn overgenomen, geen uitleg. Niet publiceren zonder
  toestemming van woorden.org; zie docs/sources.md.
"""
PLACEHOLDERS = re.compile(r"\b(iemand|iemands|iets|ergens|zich|zijn eigen)\b", re.I)
SENTENCE_START = re.compile(r"^(wie|als|wat|waar|wanneer|beter|zo|hoe|men|die|dat)\b", re.I)


def canonical(form: str) -> str:
    """Hoofdletter vooraan, geen punt achteraan. Vormen met 't of 'm blijven zo."""
    s = form.strip().rstrip(".").strip()
    if s and s[0].isalpha():
        s = s[0].upper() + s[1:]
    return s


def looks_like_sentence(form: str) -> bool:
    """Ruwe sorteerhint (geen label): uitdrukkingen in de infinitief komen achteraan."""
    s = form.strip().rstrip(".!?").lower()
    if SENTENCE_START.match(s) or "," in s:
        return True
    return not (PLACEHOLDERS.search(s) or s.split()[-1].endswith(("en", "n")))


_PARSED: dict[str, list] = {}  # gecachete pagina's veranderen nooit: elk bestand maar één keer parsen


def collect_from_cache(cache: Path) -> dict[str, dict]:
    pattern = re.compile(r"(.+)_p(\d{4})\.html$")
    found: dict[str, dict] = {}
    for path in sorted(cache.glob("*_p*.html")):
        m = pattern.match(path.name)
        if not m:
            continue
        query, page = m.group(1), int(m.group(2))
        if path.name not in _PARSED:
            _PARSED[path.name] = parse_page(path.read_text(encoding="utf-8"))[0]
        for section, form in _PARSED[path.name]:
            if section == "dialect":
                continue
            key = normalise_key(form)
            if key and key not in found:
                url = f"{SEARCH}?{urllib.parse.urlencode({'woord': query, 'page': page})}"
                found[key] = {"form": form, "url": url}
    return found


def build(verbose: bool = True) -> dict:
    paths = load_paths()
    cache = paths["raw_dir"] / "woorden_org"
    out = paths["interim_dir"] / "proverbs.jsonl"
    if not cache.exists():
        sys.exit(f"Geen cache gevonden in {cache}.")

    found = collect_from_cache(cache)
    existing = []
    if out.exists():
        with out.open(encoding="utf-8") as fh:
            existing = [json.loads(line) for line in fh if line.strip()]
    # Andere versies hadden andere velden: hou precies FIELDS over. Ingevulde waarden
    # blijven behouden; een veld dat ontbrak, komt erbij als null.
    existing = [{k: r.get(k) for k in FIELDS} for r in existing]
    known = {normalise_key(r["canonical_form"]) for r in existing}
    next_id = max((int(r["proverb_id"][1:]) for r in existing), default=0) + 1

    new = [v for k, v in found.items() if k not in known]
    new.sort(key=lambda v: (not looks_like_sentence(v["form"]), normalise_key(v["form"])))
    records = list(existing)
    for v in new:
        records.append({
            "proverb_id": f"p{next_id:04d}",
            "canonical_form": canonical(v["form"]),
            "paraphrase": None,
            "type": None,
            "source": f"woorden.org ({v['url']})",
        })
        next_id += 1

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out)
    out.with_name(out.name + ".meta.yaml").write_text(META, encoding="utf-8")

    if verbose:
        print(f"{len(found)} vormen in de cache, {len(existing)} al in het bestand, {len(new)} toegevoegd.")
        print(f"Totaal {len(records)} regels in {out}.")
    return {"total": len(records), "added": len(new), "path": out}


if __name__ == "__main__":
    build(verbose=True)
