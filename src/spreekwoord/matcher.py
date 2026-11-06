"""The real find_proverbs: rule-based, without a language model.

Finds a proverb regardless of capitals and accents, and handles what the lexicon forms contain:
- optional parts and alternatives: "Een harde dobber (zijn/worden)", "kouwe/koude", "x / y";
- placeholders: iemand, iemands, iets, ergens match a few words; zich, je, zijn match their variants;
- verbs at the end of a form: conjugated ("hing aan haar lippen") and moved within the sentence.

Limits: it cannot see whether words are meant literally, it does not inflect nouns or adjectives, and
verbs inside sentence proverbs must appear as written. Short forms with few specific words only match
in their written order, which keeps false matches down at the cost of missing some real uses.
"""
from __future__ import annotations

import itertools
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from spreekwoord.matching_stub import load_lexicon
from spreekwoord.paths import load_paths

_TOKEN = re.compile(r"\w+(?:['’`]\w+)*|['’`]\w+", re.UNICODE)
_SENTENCE_END = re.compile(r"[.!?;:]")
_MAX_EXPANSIONS = 64
_VERB_WINDOW = 8
_MAX_VERB_GAP = 3

# Placeholder -> most words it may stand for.
_GAPS = {"iemand": 3, "iets": 3, "iemands": 2, "ergens": 2}
_SWAPS = {
    "zich": {"zich", "zichzelf", "me", "mij", "je", "ons", "hem", "haar", "hen"},
    "je": {"je", "jij", "u", "zich", "me", "ons"},
    "zijn": {"zijn", "haar", "hun", "mijn", "jouw", "je", "onze", "ons", "uw"},
}
_ARTICLES = {"de", "het", "een", "t"}
# Common words that say little about which proverb is meant.
_GENERIC = _ARTICLES | set(
    "aan achter af als bij bij dat dan die door en er geen haar hem hen hij hun iemand iemands iets in "
    "is ik je jij kunnen maar me men met na naar niet nog of om onder ons op over te tegen tot u uit "
    "van voor was we wel wie zich zij zijn zo ze".split()
)
_NOT_VERBS = {"men", "den", "dan", "wen", "ben", "van", "aan", "op", "tegen", "boven", "beneden", "binnen",
              "buiten", "achteraan", "dichtbij", "alleen", "even", "tien", "zeven", "negen", "ogen", "open"}
# infinitive: past singular, past plural, participle
_IRREGULAR = {
    v: f.split()
    for v, f in {
        "zijn": "was waren geweest", "hebben": "had hadden gehad", "gaan": "ging gingen gegaan",
        "komen": "kwam kwamen gekomen", "doen": "deed deden gedaan", "staan": "stond stonden gestaan",
        "slaan": "sloeg sloegen geslagen", "zien": "zag zagen gezien", "jagen": "joeg joegen gejaagd", "kijken": "keek keken gekeken",
        "lopen": "liep liepen gelopen", "liggen": "lag lagen gelegen", "zitten": "zat zaten gezeten",
        "houden": "hield hielden gehouden", "geven": "gaf gaven gegeven", "nemen": "nam namen genomen",
        "krijgen": "kreeg kregen gekregen", "vallen": "viel vielen gevallen", "breken": "brak braken gebroken",
        "snijden": "sneed sneden gesneden", "trekken": "trok trokken getrokken", "bijten": "beet beten gebeten",
        "blijven": "bleef bleven gebleven", "vinden": "vond vonden gevonden", "weten": "wist wisten geweten",
        "kunnen": "kon konden gekund", "moeten": "moest moesten gemoeten", "willen": "wilde wilden gewild",
        "zullen": "zou zouden", "mogen": "mocht mochten gemogen", "laten": "liet lieten gelaten",
        "brengen": "bracht brachten gebracht", "denken": "dacht dachten gedacht", "kopen": "kocht kochten gekocht",
        "zoeken": "zocht zochten gezocht", "worden": "werd werden geworden", "zeggen": "zei zeiden gezegd",
        "spreken": "sprak spraken gesproken", "steken": "stak staken gestoken", "schieten": "schoot schoten geschoten",
        "schrijven": "schreef schreven geschreven", "drijven": "dreef dreven gedreven", "rijden": "reed reden gereden",
        "lijken": "leek leken geleken", "blijken": "bleek bleken gebleken", "wijzen": "wees wezen gewezen",
        "grijpen": "greep grepen gegrepen", "knijpen": "kneep knepen geknepen", "piepen": "piepte piepten gepiept",
        "bieden": "bood boden geboden", "kiezen": "koos kozen gekozen", "vliegen": "vloog vlogen gevlogen",
        "liegen": "loog logen gelogen", "bedriegen": "bedroog bedrogen bedrogen", "schuiven": "schoof schoven geschoven",
        "kruipen": "kroop kropen gekropen", "sluiten": "sloot sloten gesloten", "ruiken": "rook roken geroken",
        "dragen": "droeg droegen gedragen", "vragen": "vroeg vroegen gevraagd", "varen": "voer voeren gevaren",
        "graven": "groef groeven gegraven", "scheren": "schoor schoren geschoren", "wegen": "woog wogen gewogen",
        "bewegen": "bewoog bewogen bewogen", "vechten": "vocht vochten gevochten", "zingen": "zong zongen gezongen",
        "springen": "sprong sprongen gesprongen", "dringen": "drong drongen gedrongen", "drinken": "dronk dronken gedronken",
        "stinken": "stonk stonken gestonken", "zinken": "zonk zonken gezonken", "klinken": "klonk klonken geklonken",
        "binden": "bond bonden gebonden", "winden": "wond wonden gewonden", "beginnen": "begon begonnen begonnen",
        "winnen": "won wonnen gewonnen", "spinnen": "spon sponnen gesponnen", "zwemmen": "zwom zwommen gezwommen",
        "eten": "at aten gegeten", "vergeten": "vergat vergaten vergeten", "meten": "mat maten gemeten",
        "treden": "trad traden getreden", "lezen": "las lazen gelezen", "wassen": "waste wasten gewassen",
        "hangen": "hing hingen gehangen", "vangen": "ving vingen gevangen", "gooien": "gooide gooiden gegooid",
        "smijten": "smeet smeten gesmeten", "slijten": "sleet sleten gesleten", "schijten": "scheet scheten gescheten",
        "wrijven": "wreef wreven gewreven", "stijgen": "steeg stegen gestegen", "zwijgen": "zweeg zwegen gezwegen",
        "buigen": "boog bogen gebogen", "zuigen": "zoog zogen gezogen", "bakken": "bakte bakten gebakken",
        "braden": "braadde braadden gebraden", "scheiden": "scheidde scheidden gescheiden", "raden": "raadde raadden geraden",
        "stoten": "stootte stootten gestoten", "lachen": "lachte lachten gelachen", "heten": "heette heetten geheten",
    }.items()
}


def _fold(word: str) -> str:
    """Lower case, no accents, and one way of writing an apostrophe at the start or inside a word."""
    decomposed = unicodedata.normalize("NFKD", word.lower())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return plain.replace("’", "'").replace("`", "'").lstrip("'")


def verb_forms(infinitive: str) -> set[str]:
    """The written forms of a Dutch verb, from its infinitive. Rules plus the common strong verbs."""
    forms = {infinitive}
    forms.update(_IRREGULAR.get(infinitive, ()))
    if infinitive == "zijn":
        return forms | {"ben", "bent", "is"}
    if infinitive == "hebben":
        return forms | {"heb", "hebt", "heeft"}
    if infinitive in ("gaan", "staan", "slaan", "doen", "zien"):
        stem = infinitive[:-1]
        return forms | {stem, stem + "t"}
    if infinitive.endswith("en") and len(infinitive) > 3:
        base = infinitive[:-2]
    elif infinitive.endswith("n") and len(infinitive) > 2:
        base = infinitive[:-1]
    else:
        return forms
    stem = base
    if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in "aeiou":
        stem = stem[:-1]  # zett -> zet
    elif len(stem) >= 2 and stem[-1] not in "aeiou" and stem[-2] in "aeou" and (
        len(stem) < 3 or stem[-3] not in "aeiou"
    ):
        stem = stem[:-1] + stem[-2] + stem[-1]  # lop -> loop
    if stem.endswith("v"):
        stem = stem[:-1] + "f"
    elif stem.endswith("z"):
        stem = stem[:-1] + "s"
    forms |= {stem, stem + "t" if not stem.endswith("t") else stem}
    if infinitive not in _IRREGULAR:
        for ending in ("te", "de", "ten", "den"):
            forms.add(stem + ending)
        forms |= {"ge" + stem, "ge" + stem + "t", "ge" + stem + "d", "ge" + infinitive}
    return {_fold(form) for form in forms}


def _expand_text(form: str) -> list[str]:
    """Every written version of a lexicon form: optional parts and alternatives filled in."""
    versions = [part.strip() for part in re.split(r"\s+/\s+|(?<=[.!?])\s+/\s*", form)]
    result: list[str] = []
    for version in versions:
        parts = re.split(r"(\([^()]*\))", version)
        options: list[list[str]] = []
        for part in parts:
            if part.startswith("(") and part.endswith(")"):
                options.append(["", *part[1:-1].split("/")])
            else:
                options.append([part])
        for combination in itertools.islice(itertools.product(*options), _MAX_EXPANSIONS):
            result.extend(_expand_slashes("".join(combination)))
    return list(dict.fromkeys(" ".join(r.split()) for r in result if r.strip()))[:_MAX_EXPANSIONS]


def _expand_slashes(text: str) -> list[str]:
    words = text.split()
    options = [word.split("/") if "/" in word else [word] for word in words]
    return [" ".join(c) for c in itertools.islice(itertools.product(*options), _MAX_EXPANSIONS)]


@dataclass(frozen=True)
class _Pattern:
    proverb_id: str
    elements: tuple  # each is a frozenset of accepted words, or an int: at most this many free words
    verb: frozenset | None
    strict: bool  # few specific words: only in written order, with nothing moved
    verb_optional: bool


def _is_verb_form(words: list[str]) -> bool:
    last = words[-1]
    return len(words) >= 2 and last.endswith("n") and last not in _NOT_VERBS and len(last) >= 4 or (
        len(words) >= 2 and last == "zijn"
    )


def _build(proverb_id: str, text: str) -> list[_Pattern]:
    words = [_fold(token) for token in _TOKEN.findall(text)]
    words = [word for word in words if word]
    if not words:
        return []
    verb = None
    if _is_verb_form(words):
        verb, words = verb_forms(words[-1]), words[:-1]
    elements: list = []
    for word in words:
        if word in _GAPS:
            elements.append(_GAPS[word])
        else:
            elements.append(frozenset(_SWAPS.get(word, {word})))
    while elements and isinstance(elements[0], int):
        elements.pop(0)
    if not elements:
        return []
    literal = [w for w in words if w not in _GAPS]
    specific = [w for w in literal if w not in _GENERIC]
    if verb is not None and text.split()[-1].lower().strip(".,!?") not in _GENERIC:
        specific.append("verb")
    if not specific:
        return []  # only common words, so it would match ordinary sentences
    strict = len(specific) < 2
    verb_set = frozenset(verb) if verb else None
    if strict and verb_set:
        # Written order only: the verb is simply the next required word, also after a placeholder.
        elements.append(verb_set)
        verb_set = None
    while elements and isinstance(elements[-1], int):
        elements.pop()
    # The verb may be left out only when the rest is clearly this proverb.
    optional = verb_set is not None and len([w for w in literal if w not in _GENERIC]) >= 3
    patterns = [_Pattern(proverb_id, tuple(elements), verb_set, strict, optional)]
    if len(elements) >= 2 and isinstance(elements[0], frozenset) and elements[0] <= _ARTICLES and (
        len(specific) >= 1
    ):
        rest = tuple(elements[1:])
        if not isinstance(rest[0], int):
            patterns.append(_Pattern(proverb_id, rest, verb_set, strict, optional))
    return patterns


@dataclass(frozen=True)
class _Index:
    by_word: dict  # word -> patterns that require it
    ids: tuple


def _build_index(path: Path) -> _Index:
    patterns: list[_Pattern] = []
    entries = load_lexicon(path)
    for entry in entries:
        for form in (entry["canonical_form"], *entry["variants"]):
            for version in _expand_text(form):
                patterns.extend(_build(entry["proverb_id"], version))
    counts: dict[str, int] = {}
    for pattern in patterns:
        for element in pattern.elements:
            if isinstance(element, frozenset):
                for word in element:
                    counts[word] = counts.get(word, 0) + 1
    by_word: dict[str, list[_Pattern]] = {}
    for pattern in dict.fromkeys(patterns):
        # Filed under the rarest required word, so each text only tries a few patterns.
        anchor = min(
            (e for e in pattern.elements if isinstance(e, frozenset)),
            key=lambda e: sum(counts[w] for w in e),
        )
        for word in anchor:
            by_word.setdefault(word, []).append(pattern)
    return _Index(by_word, tuple(e["proverb_id"] for e in entries))


_cache: dict = {}


def _index_for(path: Path) -> _Index:
    """Rebuilt when the file changes. The location comes from the paths config on every call."""
    stat = path.stat()  # a missing lexicon raises FileNotFoundError
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if _cache.get("key") != key:
        _cache.update(key=key, index=_build_index(path))
    return _cache["index"]


def _match_core(elements: tuple, tokens: list[str], start: int, limit: int) -> int | None:
    """The end of the elements starting at token `start`, or None. Stays within the sentence."""
    if not elements:
        return start
    head, rest = elements[0], elements[1:]
    if isinstance(head, int):
        for skip in range(1, head + 1):
            if start + skip > limit:
                return None
            end = _match_core(rest, tokens, start + skip, limit)
            if end is not None:
                return end
        return None
    if start < limit and tokens[start] in head:
        return _match_core(rest, tokens, start + 1, limit)
    return None


def _locate(pattern: _Pattern, tokens: list[str], first: int, limit: int, sentence_start: int):
    """The token range of this pattern starting at `first`, or None."""
    end = _match_core(pattern.elements, tokens, first, limit)
    if end is None:
        return None
    if pattern.verb is None:
        return first, end
    if end < limit and tokens[end] in pattern.verb:
        return first, end + 1
    if not pattern.strict:
        for position in range(end + 1, min(limit, end + 1 + _MAX_VERB_GAP)):
            if tokens[position] in pattern.verb:
                return first, position + 1
        for position in range(first - 1, max(sentence_start, first - _VERB_WINDOW) - 1, -1):
            if tokens[position] in pattern.verb:
                return position, end
    return (first, end) if pattern.verb_optional else None


def find_proverbs(text: str) -> list[dict]:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    index = _index_for(load_paths()["lexicon"])
    found = [m for m in _TOKEN.finditer(text)]
    tokens = [_fold(m.group()) for m in found]
    # Sentence number per token, so that a form cannot match across a sentence end.
    ends: list[int] = []
    sentence_of: list[int] = []
    current = 0
    for position, match in enumerate(found):
        sentence_of.append(current)
        following = text[match.end() : found[position + 1].start()] if position + 1 < len(found) else ""
        if _SENTENCE_END.search(following) or position + 1 == len(found):
            ends.append(position + 1)
            current += 1
    candidates = list(dict.fromkeys(p for word in set(tokens) for p in index.by_word.get(word, ())))
    spans_by_id: dict[str, set[tuple[int, int]]] = {}
    for pattern in candidates:
        for first in range(len(tokens)):
            sentence = sentence_of[first]
            limit = ends[sentence]
            start_of_sentence = ends[sentence - 1] if sentence else 0
            located = _locate(pattern, tokens, first, limit, start_of_sentence)
            if located:
                span = (found[located[0]].start(), found[located[1] - 1].end())
                spans_by_id.setdefault(pattern.proverb_id, set()).add(span)
    matches = []
    for proverb_id, spans in spans_by_id.items():
        kept: list[tuple[int, int]] = []
        for start, end in sorted(spans, key=lambda s: (s[0] - s[1], s[0])):
            if all(end <= other_start or start >= other_end for other_start, other_end in kept):
                kept.append((start, end))
        matches.extend(
            {"proverb_id": proverb_id, "span": [start, end], "matched_text": text[start:end]}
            for start, end in kept
        )
    return sorted(matches, key=lambda m: (m["span"], m["proverb_id"]))
