# Stappenplan run v8

Elke stap heeft een commando (`bash scripts/run_all.sh <stap>`, of de losse commando's eronder) en een
controle. Ga pas naar de volgende stap als de controle klopt. Op Colab: zet
`export SPREEKWOORD_PATHS=configs/paths.colab.yaml` in dezelfde `%%bash`-cel.

## 0. Code binnenhalen

De wijzigingen zitten in `v8.patch` (tegen de code uit de zip) en als volledige bestanden in de zip.

```bash
git checkout person-b && git checkout -b reward-v8
git apply --check v8.patch && git apply v8.patch
```

- [ ] `git apply --check` meldt niets. Botst er iets, dan is jullie branch verder dan de zip: kopieer
      de bestanden uit de zip en bekijk `git diff`.
- [ ] De zip bevatte geen `configs/`-map. Jullie `configs/train.yaml`, `paths.yaml`, `data_sources.yaml`
      en de rest blijven zoals ze zijn; v8 komt in een apart bestand (stap 2).
- [ ] Verdeling volgens AGENTS.md: reward, retrieval, training en prompts zijn van Person B. Twee
      wijzigingen raken het werk van Person A en horen in een eigen PR met review: het meta-filter in
      `textgen.py` en de lexicon-audit (alleen lezen, het lexicon zelf verandert niet).
      `docs/interface.md` verandert niet.

## 1. Setup en tests

```bash
bash scripts/run_all.sh setup        # uv sync --frozen && uv run pytest -q
```

- [ ] Alle tests groen. In mijn omgeving faalden alleen 5 tests die `configs/generate_texts.yaml` en
      `configs/lexicon.yaml` nodig hebben. Die zaten niet in de zip; bij jullie horen ze te slagen.
- [ ] Nieuw: `tests/test_reward_v8.py` (o.a. "goede herschrijving wint van elke v7-truc") en
      `tests/test_v8_pipeline_parts.py`, plus een v8-smoketest in `tests/test_pipeline_smoke.py`.

## 2. Config maken en NLI-model vastzetten

```bash
uv run python -c "from huggingface_hub import HfApi; print(HfApi().model_info('MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7').sha)"
# zet die hash bij nli.revision in configs/train.v8.patch.yaml
bash scripts/run_all.sh config       # -> configs/train.v8.yaml   (WITH_PROMPT=1 voor de nieuwe prompt)
```

- [ ] `nli.revision` is een commit-hash. De guards weigeren anders een echte run.
- [ ] `configs/train.v8.yaml` heeft jullie eigen `model`, `embedder`, `prompt`, `lora`, `generation`
      en `smoke`, en `run_name` eindigt op `-v8`.
- [ ] Prompt: zonder `WITH_PROMPT=1` blijft jullie prompt staan. De voorgestelde prompt vraagt om
      hoogstens één of twee passende spreekwoorden en verbiedt weglaten en verzinnen. Kies er één en
      houd die vast voor alle seeds.
- [ ] Zet `nli` en de nieuwe modelnaam in `configs/data_sources.yaml` (regel 5). Het model heeft een
      MIT-licentie; Nederlands zit in de talen waarop het is getraind.

## 3. Controles vóór training (dit is de belangrijkste stap)

```bash
bash scripts/run_all.sh check
```

Dit draait drie dingen:

**a. Lexicon-audit** (`outputs/diagnostics/lexicon_audit.csv`, opent in Excel)
- [ ] Loop de lijst door: vormen van één woord ("Honger"), dubbele vormen (p0955/p1357 "Beer op
      sokken"), dubbele betekenissen en ingangen die vaak gebruikt worden.
- [ ] Vermoedelijk geen spreekwoord, controleer in de bron: p5121 "Zachtgekookt ei", p3677 "Helse
      steen", p3599 "Mezzo piano", p1824 "Een tegenslag", p1395 "Eén liedje van verlangen". Let op:
      p2823 "een leven als een oordeel" is wél een uitdrukking (veel lawaai).
- [ ] Zet afgekeurde ids in `lexicon_filter.exclude_ids` van de patch en draai stap 2 opnieuw. Het
      lexicon zelf aanpassen doet Person A, in `data/interim`. Nooit in `data/gold`.

**b. Reward-check (de poort)**
- [ ] Het commando stopt met exit 1 als de Spearman-correlatie tussen de v8-reward en de beoordelingen
      lager is dan 0,5 (`MIN_SPEARMAN`). Ter vergelijking: v7 haalt −0,29 (paarsgewijze
      overeenstemming 0,39).
- [ ] Bekijk in `reward_check_v8.json` de `largest_disagreements` en de correlatie per onderdeel:
      `fit vs passendheid`, `faithfulness vs betekenis`, `integration vs natuurlijkheid`.
- [ ] Onder de poort? Pas één drempel tegelijk aan in de patch (vooral `fit.low/high` en
      `faithfulness.recall/precision`), maak de config opnieuw en check opnieuw. Noteer elke poging.
      Dit is afstemmen op dev, dat mag; test blijft dicht.
- [ ] Let op: de beoordelingen in `data/interim/reward_check/` komen van Claude, niet van mensen.
      Een goede score hier is een eerste signaal, geen validatie (zie stap 7).

**c. Kandidaten** (`outputs/retrieval/dev.candidates.jsonl` en `train.candidates.jsonl`)
- [ ] Neem 20 dev-teksten: zit er per tekst minstens één passende kandidaat tussen? Het veld `fit`
      geeft de NLI-score per kandidaat.
- [ ] Hoeveel train-teksten houden geen kandidaat over (`min_fit: 0.5`)? Is dat meer dan ongeveer 30%,
      verlaag `min_fit` of verhoog `rerank.pool`. Anders blijven er te weinig trainingsteksten over.
- [ ] Geen spreekwoord is kandidaat in meer dan 5% van de train-teksten (`max_candidate_share`).

## 4. Smoke run

```bash
bash scripts/run_all.sh smoke
```

- [ ] Draait zonder fouten en logt `reward_parts/faithfulness` en `reward_parts/form`.
- [ ] Meet hoe lang een trainingsstap duurt met NLI erbij en zet dat in de tabel in de README
      (gemeten, niet geschat).

## 5. Training (3 seeds)

```bash
git add -A && git commit -m "Run v8 config"     # guards eisen een schone git tree
bash scripts/run_all.sh train                   # SEEDS="13 14 15" standaard
```

- [ ] In `run_meta.yaml` → `sessions[].train_data`: hoeveel teksten zijn weggevallen (meta / geen
      kandidaat), en hoeveel er over zijn (`kept`).
- [ ] Houd in `log_history.json` de waarden `reward_parts/*` in de gaten:
  - `faithfulness` en `coverage` blijven hoog (> 0,8). Zakken ze, dan gaat het model weer schrappen.
  - `dumped` en `form` blijven bijna 0.
  - `fit` stijgt, `total` stijgt. Stijgt `total` maar zakt `fit`, kijk dan naar de completions
      (`log_completions: true`).
- [ ] Na elke checkpoint 10 completions met de hand lezen. Nieuwe trucs van het model zie je eerst
      daar, en pas veel later in de cijfers.

## 6. Evaluatie op dev

```bash
bash scripts/run_all.sh eval        # adapter per seed + basismodel, evaluate en compare
```

- [ ] `dev.report.json` per seed: `share_with_new_proverb`, `mean_new_proverbs` (verwacht 1–2),
      `distinct_proverbs_used` (hoger dan v7), `most_used_proverbs` (geen enkel spreekwoord domineert),
      `share_form_flag` bijna 0 en `share_unchanged` niet hoog.
- [ ] `dev.comparison.json`: verschil met het basismodel, met betrouwbaarheidsinterval, per onderdeel.
- [ ] Draai `reward-check` ook op de nieuwe v8-generaties, met nieuwe beoordelingen (stap 7).

## 7. Menselijke validatie (verplicht vóór conclusies)

```bash
bash scripts/run_all.sh rate        # blinde beoordelingsbladen per beoordelaar
# twee mensen vullen beoordeling_persoonA.csv en beoordeling_persoonB.csv in, los van elkaar
bash scripts/run_all.sh validate    # -> metric_validation.json
```

- [ ] Gewogen kappa tussen beoordelaars ≥ 0,4 per schaal. Lager: bespreek de instructies, niet de scores.
- [ ] Spearman reward ↔ `totaal` ≥ 0,5, en het interval ligt boven 0.
- [ ] `precision`: van de herschrijvingen boven de reward-drempel krijgt een ruime meerderheid ≥ 4.
- [ ] Haalt v8 dit niet, dan geen test-run. Terug naar stap 3 met de nieuwe beoordelingen als poort.

## 8. Eindrapport op test (één keer)

```bash
bash scripts/run_all.sh final       # test --final voor basis en 3 seeds, compare, seeds-summary
```

- [ ] Alleen na stap 7. Daarna verandert er niets meer aan reward of config voor dit rapport.
- [ ] Vermeld in het rapport: lexicon-concept met ongecontroleerde betekenissen (zolang dat zo is),
      `nli`-model en -revisie, en dat de eerste reward-check op Claude-beoordelingen rustte.

## Wat er in de code is veranderd

| Probleem in v7 | Wijziging | Bestand |
|---|---|---|
| `fit` mat het onderwerp (Spearman 0,09) | `fit.method: nli`: P(brontekst ⇒ betekenis) | `reward.py`, `semantic.py` |
| Weggelaten/verzonnen zinnen bleven onopgemerkt (`meaning` = 1 bij 89/100) | `faithfulness`: recall en precisie per zin via NLI | `reward.py` |
| `integration` beloonde schrappen van bronwoorden | `mode: placement`: eigen zin of verwerkt = 1, vastgeplakt aan onveranderde zin = 0,5 | `reward.py` |
| Eén "Beer op sokken" telde dubbel; "Honger" binnen "Honger is de beste kok" | overlap: langste match telt; `lexicon_filter.min_form_words` | `reward.py`, `lexicon_filter.py` |
| Lijsten en "'X' - zin"-koppen kostten niets (`dump_penalty: 0`) | koppen met streepje en zinnen van alleen spreekwoorden tellen als dump; straf 0,5 | `reward.py`, patch |
| Tweede spreekwoord telde volledig mee, 2 toegestaan bij ≥ 2 zinnen | `decay 0.5`, `max_per_sentence 0.34` | patch |
| Herhaling, "stam/boom", afgekapte tekst gratis | `form`-straf | `reward.py` |
| Kandidaten op onderwerp, één spreekwoord in 14% van de teksten | NLI-herrangschikking, `min_fit`, `max_candidate_share` | `retrieval.py`, `examples.py` |
| Prompt toonde "stam/boom" | één leesbare vorm | `prompts.py`, `lexicon_filter.py` |
| AI-weigeringen als brontekst | `meta_reason`; `train_data.drop_meta` | `textgen.py`, `training.py` |
| Afgekapt op 256 tokens | 384 + `mask_truncated_completions` | patch |
| Geen snelle controle vóór training | `run.py reward-check`, `run.py audit-lexicon` | `diagnostics.py`, `run.py` |

Een correctie op mijn eerdere uitleg: in v7 leverde een spreekwoord *boven* de toegestane twee niets
op. Het werd niet meegeteld en kostte 0,5. Volproppen kwam doordat bijna elke tekst er twee mocht
hebben en het tweede volledig meetelde (`decay 1.0`).
