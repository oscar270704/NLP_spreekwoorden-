---
language:
- nl
license: cc-by-4.0
pretty_name: Spreekwoordenrijk – Nederlandse spreekwoorden en invoerteksten
task_categories:
- text-generation
tags:
- spreekwoorden
- proverbs
- dutch
- synthetic
- reinforcement-learning
size_categories:
- 1K<n<10K
configs:
- config_name: lexicon
  data_files: lexicon.jsonl
- config_name: teksten
  default: true
  data_files:
  - split: train
    path: teksten/train.jsonl
  - split: validation
    path: teksten/validation.jsonl
  - split: test
    path: teksten/test.jsonl
- config_name: annotatie_pilot
  data_files: annotaties/pilot.jsonl
- config_name: annotatie_onzeker
  data_files: annotaties/onzeker.jsonl
- config_name: annotatie_dev_controle
  data_files: annotaties/dev_controle.jsonl
---

# Spreekwoordenrijk: Nederlandse spreekwoorden en invoerteksten

Versie 1.0 · december 2026

## Samenvatting

Deze dataset is gemaakt om een klein taalmodel te leren een Nederlandse tekst te herschrijven met passende spreekwoorden, zonder de betekenis te verliezen. Hij bestaat uit drie delen:

- **lexicon**: 1037 Nederlandse spreekwoorden, elk met een korte parafrase van de figuurlijke betekenis;
- **teksten**: 1300 korte alledaagse teksten (1000 train, 100 validation, 200 test), elk geschreven rond één doelspreekwoord uit het lexicon, zonder dat spreekwoord te noemen;
- **annotaties**: de menselijke controles: een pilot van 30 items, de annotatie van 235 onzekere items en de controle van de 100 validation-teksten.

De dataset hoort bij een project voor het vak Geavanceerde taalverwerking (KU Leuven, 2026–2027). Daarin wordt een klein LLM met GRPO getraind om zo veel mogelijk passende spreekwoorden te gebruiken.

- **Taal:** Nederlands (vooral Belgisch-Nederlands perspectief)
- **Gemaakt door:** Troy van Leuken en Oscar Van Eldere
- **Code:** [GitHub-repository](https://github.com/oscar270704/NLP_spreekwoorden-). `scripts/export_release.py` maakt de bestanden van deze dataset, `scripts/release_stats.py` reproduceert alle getallen in deze card.

## Gebruik

```python
from datasets import load_dataset

teksten = load_dataset("OscarVanEldere/spreekwoordenrijk", "teksten")
lexicon = load_dataset("OscarVanEldere/spreekwoordenrijk", "lexicon", split="train")

voorbeeld = teksten["test"][0]
doel = lexicon.filter(lambda r: r["proverb_id"] == voorbeeld["doel_proverb_id"])[0]
print(voorbeeld["text"], "→", doel["canonical_form"])
```

**Bedoeld voor:** trainen en evalueren van modellen die spreekwoorden herkennen of toepassen in een tekst, retrieval van passende spreekwoorden, en onderzoek naar figuurlijke taal in het Nederlands.

**Niet bedoeld als:** een volledig of normatief woordenboek van Nederlandse spreekwoorden. De meeste parafrases zijn niet door een mens nagekeken (zie Beperkingen).

## Structuur

### `lexicon`

| Veld | Type | Beschrijving |
|---|---|---|
| `proverb_id` | string | vaste sleutel, bv. `p0001` |
| `canonical_form` | string | het spreekwoord; een `/` geeft alternatieve woorden aan (28 items) |
| `variants` | list[string] | andere vormen van hetzelfde spreekwoord |
| `paraphrase` | string | de figuurlijke betekenis in één korte zin |
| `nagekeken` | bool | `true` als de parafrase door een annotator is nagekeken (149 items) |
| `bron` | string | waar de vorm gevonden is |

```json
{"proverb_id": "p0001", "canonical_form": "'s Lands wijs, 's lands eer", "variants": [], "paraphrase": "Je moet je aanpassen aan de gewoonten van het land of de plek waar je bent.", "nagekeken": false, "bron": "woorden.org"}
```

### `teksten`

| Veld | Type | Beschrijving |
|---|---|---|
| `text_id` | string | bv. `train-00000` |
| `text` | string | de invoertekst, 4 zinnen, 30–57 woorden (gemiddeld 38) |
| `persona_id` | string | wie er aan het woord is: student, ouder, verpleegkundige, ondernemer, gepensioneerde, leerkracht, bouwvakker of kantoormedewerker |
| `topic` | string | een vrij gekozen onderwerp |
| `doel_proverb_id` | string | het spreekwoord waarrond de tekst geschreven is (sleutel in `lexicon`) |

| Split | Teksten | Verschillende doelspreekwoorden |
|---|---|---|
| train | 1000 | 335 |
| validation | 100 | 92 |
| test | 200 | 162 |

```json
{"text_id": "test-00000", "text": "Mijn bedrijf begon twintig jaar geleden met mij alleen in een garage. Elk jaar kwam er een klant of medewerker bij. Nu werken er honderd mensen. Het is allemaal stap voor stap gegroeid.", "persona_id": "ondernemer", "topic": "een bedrijf dat langzaam opgebouwd is", "doel_proverb_id": "p4298"}
```

### Annotaties (`annotatie_pilot`, `annotatie_onzeker`, `annotatie_dev_controle`)

Elk annotatiebestand is een eigen onderdeel, omdat de velden verschillen.

- `pilot`: 30 items met het type en de parafrase van twee annotatoren, en per item of de parafrases dezelfde betekenis geven (`ja`, `deels`, `nee`).
- `onzeker`: 235 items met het oorspronkelijke voorstel (type en parafrase), het nagekeken resultaat, de status (`klaar` of `verwijderen`) en de reden van verwijdering.
- `dev_controle`: per validation-tekst of het doelspreekwoord past (`ja`/`nee`) en zo niet, waarom.

## Hoe de dataset gemaakt is

### Spreekwoorden

De vormen zijn verzameld via woorden.org. Daarna zijn ze gefilterd:

- alleen spreekwoorden blijven over, volgens de definities in de annotatierichtlijnen (een vaste, volledige zin met een boodschap). Gezegden, zegswijzen en Latijnse of anderstalige uitdrukkingen zijn verwijderd;
- dubbels, verouderde en anderstalige vormen zijn verwijderd;
- de type-indeling is eerst automatisch gemaakt (spaCy, daarna Claude Opus 5.5) en voor de twijfelgevallen met de hand nagekeken.

De betekenissen zijn **niet overgenomen** uit woorden.org of een andere bron. Elke parafrase is opnieuw geschreven in eigen woorden: eerst als voorstel door Claude (Opus 5.5), voor 149 items daarna nagekeken en zo nodig herschreven door een annotator. In het lexicon staan alleen voorstellen die Claude als zeker inschatte, plus alle nagekeken items.

### Invoerteksten

De teksten zijn geschreven door Claude (Opus 5.5). Elke tekst is geschreven rond één doelspreekwoord: 4 zinnen in de ik-vorm van een persona, in letterlijke taal, zonder het doelspreekwoord en zonder andere uitdrukkingen. Meestal zijn er 4 teksten per doelspreekwoord, elk met een andere persona. Uit een pool van 1323 teksten zijn er met seed 20261118 willekeurig 1300 over de splits verdeeld. Elke tekst staat in precies één split. Een doelspreekwoord kan wel in meer splits voorkomen: alle doelspreekwoorden van validation en test komen ook in train voor, in een andere tekst.

### Annotatie

De richtlijnen staan in `docs/annotatierichtlijnen.md` in de code-repository.

- **Pilot (30 items, twee annotatoren).** Voor het type: 28 van de 30 labels gelijk, Cohen's κ = 0,877. Voor de betekenis was 73,3 % van de parafrases gelijk (95 %-interval 55,6–85,8 %) en 100 % gelijk of deels gelijk.
- **Onzekere items (235).** Een annotator controleerde het type en de parafrase van items waarvan de indeling of de betekenis onzeker was. 61 items zijn verwijderd, vooral omdat er te weinig bronnen waren (26), omdat de uitdrukking alleen een letterlijke betekenis heeft (12) of omdat bronnen elkaar tegenspraken (7). Van de voorstellen bleef het type in 52 van de 54 vergelijkbare gevallen behouden (96,3 %). De parafrase bleef behouden in 68,2 % van de gevallen, en in 81,7 % als het voorstel als zeker was ingeschat.
- **Controle van de validation-teksten (100).** Bij 25 teksten (95 %-interval 17,5–34,3 %) paste het doelspreekwoord niet goed: bij 12 paste een ander spreekwoord even goed, bij 8 paste de betekenis niet goed, en bij 5 kwam hetzelfde doelspreekwoord al eerder voor.

## Beperkingen en bias

- **Synthetische teksten van één model.** Alle teksten komen van Claude (Opus 5.5). Ze zijn kort (4 zinnen), netjes en vrij voorspelbaar van opbouw, en wijken daarin af van echte alledaagse tekst. De personaverdeling is ongelijk: weinig teksten van verpleegkundigen (37) en leerkrachten (71).
- **Het doelspreekwoord is niet het enige juiste antwoord.** Bij de controle paste bij een kwart van de validation-teksten het doel niet goed, meestal omdat een ander spreekwoord even goed past. Gebruik het doelspreekwoord dus niet als enige gouden label: een model dat een ander passend spreekwoord kiest, is niet per se fout. Alleen de validation-split is met de hand gecontroleerd.
- **Overlap tussen de splits.** De test meet of een model bekende spreekwoorden in een nieuwe situatie toepast, niet of het spreekwoorden kent die het nooit zag.
- **Parafrases zijn grotendeels niet nagekeken.** 149 van de 1037 parafrases zijn door een mens gecontroleerd; de rest is een voorstel van Claude. Slechts 7 van de 335 doelspreekwoorden in de teksten hebben een nagekeken parafrase. In de controle van onzekere items werd 32 % van de voorstellen herschreven of deels aangepast.
- **Selectie van spreekwoorden.** De lijst is afkomstig van één website en bevat ook minder bekende of verouderde spreekwoorden. De indeling als spreekwoord volgt de eigen definities van het project, die niet overal met woordenboeken overeenkomen.
- **Inhoud.** Spreekwoorden weerspiegelen oude opvattingen, bv. over rollen van mannen en vrouwen. Spreekwoorden die stereotypen of nationalisme uitdrukken, zijn bij de annotatie verwijderd, maar de lijst is daarop niet volledig gecontroleerd.

## Licentie

De parafrases, de invoerteksten en de annotaties vallen onder [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). De spreekwoordvormen zelf zijn traditionele Nederlandse spreekwoorden. De lijst is verzameld via woorden.org; de betekenissen van die site zijn niet overgenomen. De publicatie is goedgekeurd door de docent van het vak. De invoerteksten zijn gemaakt met Claude (Anthropic), en het gebruik ervan volgt ook de gebruiksvoorwaarden van Anthropic.

## Citatie

```bibtex
@misc{spreekwoordenrijk2026,
  title  = {Spreekwoordenrijk: Nederlandse spreekwoorden en invoerteksten},
  author = {van Leuken, Troy and Van Eldere, Oscar},
  year   = {2026},
  note   = {Versie 1.0, KU Leuven, Geavanceerde taalverwerking},
  url    = {https://huggingface.co/datasets/OscarVanEldere/spreekwoordenrijk}
}
```
