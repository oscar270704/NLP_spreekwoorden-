"""The real matcher on hand-checked Dutch sentences. These proverbs are test data, not the lexicon."""
from __future__ import annotations

import pytest

from spreekwoord.matcher import verb_forms
from spreekwoord.matching import find_proverbs


def row(proverb_id, form):
    return {
        "proverb_id": proverb_id,
        "canonical_form": form,
        "variants": [],
        "paraphrase": "test only",
        "type": "test only",
        "bekendheid": None,
        "regio": None,
        "source": "test",
        "licence": "not applicable",
    }


LEXICON = [
    row("kat", "De kat uit de boom kijken"),
    row("lippen", "Aan iemands lippen hangen"),
    row("zaken", "Gedane zaken nemen geen keer"),
    row("kleren", "Dat gaat je niet in de kouwe/koude kleren zitten"),
    row("pitje", "Op een klein pitje zetten"),
    row("dobber", "Een harde dobber (zijn/worden)"),
    row("bruin", "Dat kan Bruin(tje) niet trekken"),
    row("knip", "Beurs op de knip / Hand op de knip"),
    row("neus", "Iemand iets door de neus boren"),
    row("achter", "Achter iets zitten"),
    row("bloed", "Boerenverstand"),
    row("generiek", "Aan het zijn"),
    row("drup", "De druiven zijn zuur (zei de vos maar hij kon er niet bij)"),
]


@pytest.fixture(autouse=True)
def lexicon(use_lexicon):
    use_lexicon(LEXICON)


def ids(text):
    return [match["proverb_id"] for match in find_proverbs(text)]


@pytest.mark.parametrize(
    ("text", "proverb"),
    [
        ("Hij bleef de kat uit de boom kijken.", "kat"),
        ("Hij keek de kat uit de boom voordat hij iets zei.", "kat"),
        ("Ze kijkt eerst de kat uit de boom.", "kat"),
        ("DE KAT UIT DE BOOM KIJKEN", "kat"),
        ("Zij hing aan haar lippen.", "lippen"),
        ("gedane zaken nemen geen keer", "zaken"),
        ("Dat gaat je niet in de koude kleren zitten.", "kleren"),
        ("Dat gaat je niet in de kouwe kleren zitten.", "kleren"),
        ("We hebben het op een klein pitje gezet.", "pitje"),
        ("Ze zette het project op een klein pitje.", "pitje"),
        ("Dat wordt een harde dobber.", "dobber"),
        ("Dat is een harde dobber zijn.", "dobber"),
        ("Dat kan Bruintje niet trekken.", "bruin"),
        ("Dat kan Bruin niet trekken.", "bruin"),
        ("Houd je hand op de knip.", "knip"),
        ("Hij boorde zijn buurman iets door de neus.", "neus"),
        ("Dat is gewoon boerenverstand.", "bloed"),
        ("De druiven zijn zuur.", "drup"),
    ],
)
def test_finds_real_use(text, proverb):
    assert proverb in ids(text)


@pytest.mark.parametrize(
    "text",
    [
        "De kat zat de hele dag in de boom.",
        "Ze keek uit het raam naar een boom.",
        "Aan de muur hangen foto's van haar lippen en ogen.",
        "De kat uit de buurt. Ze kijken naar de boom.",
        "Hij zit achter zijn computer.",
        "Het is aan het regenen.",
        "De druiven zijn zoet.",
    ],
)
def test_ignores_ordinary_sentences(text):
    assert ids(text) == []


def test_span_covers_a_moved_verb():
    text = "Ze keek de kat uit de boom."
    assert find_proverbs(text)[0]["matched_text"] == "keek de kat uit de boom"


def test_form_does_not_cross_a_sentence_end():
    assert ids("Op een klein pitje. Zetten is lastig.") == []


def test_lexicon_changes_are_picked_up(use_lexicon):
    assert ids("Dat is gewoon boerenverstand.") == ["bloed"]
    use_lexicon([row("nieuw", "Boerenverstand")])
    assert ids("Dat is gewoon boerenverstand.") == ["nieuw"]


@pytest.mark.parametrize(
    ("infinitive", "form"),
    [
        ("zetten", "zet"),
        ("zetten", "zette"),
        ("zetten", "gezet"),
        ("lopen", "loopt"),
        ("lopen", "liep"),
        ("kijken", "keek"),
        ("jagen", "joeg"),
        ("werken", "werkte"),
        ("werken", "gewerkt"),
        ("zijn", "is"),
        ("hebben", "heeft"),
        ("gaan", "gaat"),
    ],
)
def test_verb_forms(infinitive, form):
    assert form in verb_forms(infinitive)
