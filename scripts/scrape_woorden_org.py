#!/usr/bin/env python3
"""Haal de spreekwoordvormen van woorden.org op (alleen de vormen, nooit de uitleg).

Hoe de site werkt (vastgesteld op 2026-11-04 uit de cache):
- Er is geen lijst met alle spreekwoorden, wel een zoekfunctie
  spreekwoord.php?woord=<q>&page=<n> die op stukjes tekst zoekt (q >= 2 tekens),
  alfabetisch sorteert en 50 resultaten per pagina toont.
- De site toont per zoekopdracht HOOGSTENS 11 pagina's (550 resultaten). Vraag je
  pagina 11 of verder op, dan krijg je opnieuw pagina 0. Een zoekopdracht met meer
  dan 550 treffers ("en": 4.781) is dus niet volledig op te halen.
  -> Dit script stopt per zoekopdracht zodra een pagina niets nieuws oplevert,
     en noteert welke zoekopdrachten afgekapt zijn.

Aanpak: alle 26^2 = 676 combinaties van twee letters (aa ... zz). Een vorm die
alfabetisch laat valt en alleen veelvoorkomende combinaties bevat, kan daardoor
ontbreken; het script meldt hoeveel zoekopdrachten afgekapt waren.

Beleefd scrapen:
- controleert robots.txt vóór elke run; standaard 6 s tussen verzoeken;
- weigert de site te antwoorden, dan wacht het script één keer en stopt het daarna
  netjes. Probeer dan later opnieuw; er wordt niet rond een blokkade gewerkt;
- elke opgehaalde pagina wordt gecachet in data/raw/woorden_org/, dus een herstart
  haalt niets opnieuw op. Die cache bevat de uitleg van woorden.org: data/raw/ staat
  in .gitignore, publiceer de cache nooit.

Uitvoer: data/interim/proverbs.jsonl (via build_annotation_jsonl.py), bijgewerkt om
de 3 lettercombinaties en aan het einde. Bestaande annotaties blijven behouden.

Gebruik (PyCharm: rechtermuisklik > Run):
    python scripts/scrape_woorden_org.py
    python scripts/scrape_woorden_org.py --dry-run     # 1 pagina, toont wat er geparset wordt
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.robotparser
from pathlib import Path

BASE = "https://www.woorden.org"
SEARCH = BASE + "/spreekwoord.php"
USER_AGENT = "NLP-spreekwoorden-studentproject/0.1 (KU Leuven, onderzoek; niet-commercieel)"
LICENCE_NOTE = "woorden.org: geen open licentie (c); enkel de vorm overgenomen, geen uitleg"
PAGE_SIZE = 50
SITE_MAX_RESULTS = 550  # de site toont per zoekopdracht hoogstens 11 pagina's van 50

# Alle 26^2 = 676 lettercombinaties; de veelvoorkomende eerst.
_COMMON_FIRST = [
    "en", "de", "er", "et", "an", "te", "ie", "in", "ee", "ij",
    "aa", "oo", "ge", "ve", "or", "al", "ar", "el", "is", "nd",
    "ui", "ou", "ch", "st", "ze", "wi", "ni", "oe", "eu", "om",
]
_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
ALL_BIGRAMS = [a + b for a in _ALPHABET for b in _ALPHABET]
DEFAULT_QUERIES = _COMMON_FIRST + [q for q in ALL_BIGRAMS if q not in _COMMON_FIRST]
assert len(DEFAULT_QUERIES) == 26 ** 2 == len(set(DEFAULT_QUERIES))

SECTION_PATTERNS = {
    "in_vorm": re.compile(r"spreekwoorden en uitdrukkingen bevatten", re.I),
    "in_betekenis": re.compile(r"betekenissen bevatten", re.I),
    "dialect": re.compile(r"dialectgezegden bevatten", re.I),
}
COUNT_RE = re.compile(r"^\s*(\d+)\s")


def normalise_key(form: str) -> str:
    """Sleutel voor ontdubbelen: kleine letters, zonder accenten/leestekens."""
    s = unicodedata.normalize("NFKD", form.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_page(html: str):
    """Geef (sectie, vorm) per resultaat, plus de totalen per sectie.

    Secties: "in_vorm" = de zoekterm staat in de vorm zelf (de hoofdlijst),
    "in_betekenis" = de zoekterm staat in de uitleg, "dialect" = dialectgezegden.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    items, totals = [], {}
    for head in soup.find_all(["h1", "h2"]):
        text = head.get_text(" ", strip=True)
        section = next((k for k, p in SECTION_PATTERNS.items() if p.search(text)), None)
        if section is None:
            continue
        m = COUNT_RE.match(text)
        totals[section] = int(m.group(1)) if m else None
        ol = head.find_next_sibling()
        while ol is not None and ol.name not in ("ol", "h1", "h2"):
            ol = ol.find_next_sibling()
        if ol is None or ol.name != "ol":
            continue
        for li in ol.find_all("li", recursive=False):
            for font in li.find_all("font"):  # uitleg weg
                font.decompose()
            for a in li.find_all("a"):  # links weg: dialectlabels, "Toon de uitleg op ..."
                a.decompose()
            form = li.get_text("", strip=False)
            form = form.replace("`", "'")  # de site schrijft `t en `m voor 't en 'm
            form = re.sub(r"\(\s*\)", "", form)  # lege haakjes na het weghalen van een link
            form = re.sub(r"\s+", " ", form).strip(" ,;")
            if form:
                items.append((section, form))
    return items, totals


class SiteRefuses(Exception):
    """De site weigert te antwoorden: netjes stoppen, later opnieuw proberen."""


class Fetcher:
    def __init__(self, cache_dir: Path, delay: float):
        import requests

        self.requests = requests
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.delay = delay
        self._last = 0.0
        self.n_requests = 0

    def check_robots(self):
        rp = urllib.robotparser.RobotFileParser()
        try:
            r = self.session.get(BASE + "/robots.txt", timeout=30)
        except self.requests.RequestException as e:
            raise SiteRefuses(f"robots.txt niet bereikbaar ({type(e).__name__})") from e
        rp.parse(r.text.splitlines())
        if not rp.can_fetch(USER_AGENT, SEARCH + "?woord=en"):
            sys.exit("robots.txt verbiedt spreekwoord.php: gestopt.")
        cd = rp.crawl_delay(USER_AGENT)
        if cd and cd > self.delay:
            self.delay = float(cd)
        print(f"robots.txt staat dit toe; pauze tussen verzoeken: {self.delay} s", flush=True)

    def cached(self, query: str, page: int) -> Path:
        safe = re.sub(r"[^\w-]", "_", query)
        return self.cache_dir / f"{safe}_p{page:04d}.html"

    def get(self, query: str, page: int) -> str:
        path = self.cached(query, page)
        if path.exists():
            return path.read_text(encoding="utf-8")
        url = f"{SEARCH}?{urllib.parse.urlencode({'woord': query, 'page': page})}"
        for attempt in range(2):  # hoogstens één nieuwe poging, na een minuut
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                r = self.session.get(url, timeout=30)
                self._last = time.monotonic()
                self.n_requests += 1
                if r.status_code == 200:
                    r.encoding = r.encoding or "utf-8"
                    path.write_text(r.text, encoding="utf-8")
                    return r.text
                problem = f"HTTP {r.status_code}"
            except self.requests.RequestException as e:
                self._last = time.monotonic()
                problem = type(e).__name__
            if attempt == 0:
                print(f"  site antwoordt niet ({problem}); nieuwe poging over 60 s ...", flush=True)
                time.sleep(60)
        raise SiteRefuses(f"{problem} bij {url}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", nargs="*", default=DEFAULT_QUERIES)
    ap.add_argument("--delay", type=float, default=6.0, help="seconden tussen verzoeken")
    ap.add_argument("--checkpoint-every", type=int, default=3,
                    help="werk proverbs.jsonl bij om de N lettercombinaties (0 = alleen aan het einde)")
    ap.add_argument("--dry-run", action="store_true", help="haal 1 pagina op en toon het resultaat")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_annotation_jsonl import build, load_paths  # noqa: E402

    paths = load_paths()
    f = Fetcher(paths["raw_dir"] / "woorden_org", args.delay)
    print(f"Cache: {f.cache_dir}", flush=True)
    keep = {"in_vorm", "in_betekenis"}  # dialectgezegden worden altijd weggelaten

    try:
        f.check_robots()
        if args.dry_run:
            items, totals = parse_page(f.get(args.queries[0], 0))
            print("totalen:", totals)
            for sec, form in [it for it in items if it[0] in keep][:15]:
                print(f"  [{sec}] {form}")
            return

        all_forms: set[str] = set()
        truncated: list[tuple[str, int]] = []
        n_q = len(args.queries)
        for qi, q in enumerate(args.queries, 1):
            seen_q: set[str] = set()
            total = None
            for page in range(SITE_MAX_RESULTS // PAGE_SIZE):
                from_cache = f.cached(q, page).exists()
                items, totals = parse_page(f.get(q, page))
                if page == 0:
                    total = totals.get("in_vorm") or 0
                main_forms = [form for sec, form in items if sec == "in_vorm"]
                new_q = [x for x in main_forms if normalise_key(x) not in seen_q]
                for sec, form in items:
                    if sec in keep:
                        all_forms.add(normalise_key(form))
                seen_q.update(normalise_key(x) for x in main_forms)
                if not from_cache:
                    print(f"  [{qi}/{n_q}] '{q}' pagina {page + 1}: {len(seen_q)}/{min(total, SITE_MAX_RESULTS)} "
                          f"| totaal {len(all_forms)} uniek | {f.n_requests} verzoeken", flush=True)
                if not new_q or len(seen_q) >= min(total, SITE_MAX_RESULTS):
                    break  # klaar, of de site begint zichzelf te herhalen
            if total > SITE_MAX_RESULTS:
                truncated.append((q, total))
            print(f"[{qi}/{n_q}] '{q}' klaar: {total} treffers op de site, {len(seen_q)} opgehaald "
                  f"| totaal {len(all_forms)} uniek | {f.n_requests} verzoeken", flush=True)
            if args.checkpoint_every and qi % args.checkpoint_every == 0:
                stats = build(verbose=False)
                print(f"  proverbs.jsonl bijgewerkt: {stats['total']} regels", flush=True)
    except SiteRefuses as e:
        print(f"\nDe site weigert te antwoorden ({e}). Gestopt; probeer later opnieuw. "
              f"Alles wat al opgehaald is, staat in de cache.", flush=True)
        build(verbose=True)
        return
    except KeyboardInterrupt:
        print("\nOnderbroken. Alles wat al opgehaald is, staat in de cache.", flush=True)
        build(verbose=True)
        return

    stats = build(verbose=True)
    if truncated:
        print(f"\nLet op: {len(truncated)} zoekopdrachten hadden meer dan {SITE_MAX_RESULTS} treffers; "
              f"daarvan kon de site alleen de eerste {SITE_MAX_RESULTS} tonen.")
    print(f"Klaar: {stats['total']} regels in {stats['path']}.")


if __name__ == "__main__":
    main()
