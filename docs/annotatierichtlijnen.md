# Annotatierichtlijnen

Deze richtlijnen gelden voor de pilot (30 items) en voor de annotatie van de onzekere gevallen (235 items).

## Werkwijze

1. Label alleen. Bekijk de labels van de andere annotator pas als jullie allebei klaar zijn: anders lijkt de overeenstemming hoger dan ze is.
2. Vul per item twee velden in: **type** en **parafrase**. Twijfel je, noteer dan in **opmerking** waarom.
3. Voor de betekenis mag je een woordenboek of andere bron raadplegen. Voor het type gebruik je alleen de definities hieronder: bronnen zijn het daarover vaak niet eens.
4. Je mag de vorm van een item niet aanpassen. Zie je een fout, noteer die in opmerking.

## Type

Kies precies één label.

| Label | Definitie | Voorbeeld |
|---|---|---|
| `spreekwoord` | Een vaste, volledige zin met een boodschap. De vorm en de woordvolgorde veranderen nooit. Ook een vaste vraag kan een spreekwoord zijn. | Als de kat van huis is, dansen de muizen op tafel |
| `gezegde` | Een vaste woordgroep zonder werkwoord dat je kunt vervoegen. Geen volledige zin. Ook vaste bijzinnen. | In een mum van tijd; Als puntje bij paaltje komt |
| `zegswijze` | Een vaste uitdrukking met een werkwoord waarvan je de tijd of het onderwerp kunt veranderen. | De handdoek in de ring werpen (ze hadden de handdoek al in de ring geworpen) |

### Voorbeeld per label

Uit de pilot, telkens een item waarover beide annotatoren hetzelfde label gaven.

| Label | Voorbeeld | Waarom |
|---|---|---|
| `spreekwoord` | Na regen komt zonneschijn | volledige zin met een algemene boodschap, altijd in dezelfde vorm |
| `gezegde` | Als twee druppels water | vaste woordgroep zonder werkwoord, geen volledige zin |
| `zegswijze` | Door de mand vallen | het werkwoord kan vervoegd worden ("hij viel door de mand") |

## Parafrase

Schrijf de figuurlijke betekenis in één korte zin in eenvoudig Nederlands, in je eigen woorden. Herhaal de beeldspraak niet en neem geen uitleg letterlijk over uit een bron. Bij "Iets door de vingers zien" schrijf je dus "Iets toelaten wat eigenlijk niet mag".

## Overeenstemming

**Type: Cohen's kappa.** Twee annotatoren kiezen elk een label uit dezelfde vaste lijst. Over N items is

- p_o = (aantal items met hetzelfde label) / N, de waargenomen overeenstemming;
- p_e = Σ_k (n_A,k / N)(n_B,k / N), de overeenstemming die je door toeval verwacht;
- κ = (p_o − p_e) / (1 − p_e).

Rapporteer p_o altijd mee: komt één label veel vaker voor, dan kan κ laag uitvallen terwijl de annotatoren het bijna altijd eens zijn.

**Parafrase: ja, deels of nee.** Voor vrije tekst bestaat er geen vaste labellijst, dus ook geen p_e en geen kappa. Eén beoordelaar vergelijkt per item de twee parafrases:

- `ja`: dezelfde figuurlijke betekenis, ook in andere woorden;
- `deels`: overlappend, maar de ene is ruimer of enger, of mist een element;
- `nee`: een andere betekenis, of een van beide is leeg of `?`.

Daaruit volgt een accuracy, met score 1 voor `ja`, 0 voor `nee`, en drie lezingen voor `deels`: 0 (streng: alleen `ja` is juist), 0,5, of 1 (mild: `ja` en `deels` zijn juist). Voor de strenge en de milde lezing is de score een telling k/n van juiste items; die rapporteren we met een 95 %-Wilson-interval: (p + z²/2n ± z·√(p(1 − p)/n + z²/4n²)) / (1 + z²/n), met p = k/n en z = 1,96.

## Resultaten van de pilot

30 items, annotator A (ikzelf) en annotator B (Claude Opus 5.5, in overleg met de docent als tweede annotator).

- **Type:** 28 van de 30 labels gelijk: accuracy = p_o = 0,933, p_e = 0,460, κ = 0,877.
- **Parafrase:** 22 keer `ja`, 8 keer `deels`, 0 keer `nee`.

| `deels` telt als | Juist | Accuracy | 95 %-Wilson-interval |
|---|---|---|---|
| 0 | 22/30 | 73,3 % | 55,6–85,8 % |
| 0,5 | 26/30 | 86,7 % | – |
| 1 | 30/30 | 100 % | 88,6–100 % |

### Onenigheid over het type

| Item | A | B | Besluit |
|---|---|---|---|
| Beter laat dan nooit | `zegswijze` | `spreekwoord` | `spreekwoord`: er is geen werkwoord, maar het is een vaste spreuk met een algemene boodschap, zoals "Oost west, thuis best" |
| Een gegeven paard niet in de bek kijken | `spreekwoord` | `zegswijze` | `zegswijze`: in deze infinitiefvorm is het werkwoord vervoegbaar; de volledige zin "Je moet een gegeven paard niet in de bek kijken" is wel een spreekwoord |

### Afspraken na de pilot

1. **Spreuken zonder werkwoord.** Een vaste spreuk met een algemene boodschap is een `spreekwoord`, ook zonder werkwoord.
2. **Beoordeel de vorm zoals ze er staat.** Een uitdrukking in de infinitiefvorm is een `zegswijze`, ook als er een spreekwoord met dezelfde woorden bestaat.
3. **Betekenis.** Alle 8 `deels`-gevallen waren parafrases waarvan de ene ruimer of enger is dan de andere. Voorbeeld: bij "Door de mand vallen" is "Betrapt worden" enger dan "Ontmaskerd worden: tonen dat je iets niet kunt of iets verborg".

## Annotatie van de onzekere gevallen

Ik annoteerde 235 items uit de grotere dataset. Per item gaf ik een type, een parafrase, een status (`klaar` of `verwijderen`) en zo nodig een opmerking. Voor elk item bestond al een voorstel voor het type en de betekenis, opgesteld door Claude (Opus 5.5) op basis van woorden.org. Dat voorstel vergelijken we met het nagekeken resultaat.

### Waarom deze items erin staan

| Reden | Aantal | Wat er onzeker was |
|---|---|---|
| indeling onzeker | 160 | Het type was volgens de definities niet duidelijk, en daarom in het voorstel leeg gelaten. |
| parafrase is een gok | 54 | Het type was duidelijk, maar de betekenis was een gok. |
| aanvulling tot 200 | 21 | Extra items uit de dataset, zodat er minstens 200 geannoteerde items zijn (die effectief in de uiteindelijke dataset terechtkomen; correctie voor verwijderde items). |

Bij elk voorstel stond ook hoe zeker de parafrase was: `zeker` (71), `onzeker` (39) of `gok` (104).

### Overeenstemming met het voorstel

De 21 aanvullingen hadden geen voorstel en tellen hier niet mee.

**Type.** Alleen de 54 items met "parafrase is een gok" hadden al een type. Accuracy = gelijk / (gelijk + anders) = 52/54 = 96,3 % (95 %-Wilson-interval 87,5–99,0 %).

**Betekenis.** Per item is de parafrase `behouden` (score 1), `deels` behouden of `herschreven` (score 0). Zoals in de pilot telt `deels` als 0, 0,5 of 1: accuracy = (behouden + w · deels) / totaal, met w = 0, 0,5 of 1.

| Zekerheid voorstel | Behouden | Deels | Herschreven | Totaal | Accuracy (deels = 0) | Accuracy (deels = 0,5) | Accuracy (deels = 1) |
|---|---|---|---|---|---|---|---|
| zeker | 58 | 3 | 10 | 71 | 81,7 % (71,2–89,0) | 83,8 % | 85,9 % (76,0–92,2) |
| onzeker | 30 | 1 | 8 | 39 | 76,9 % (61,7–87,4) | 78,2 % | 79,5 % (64,5–89,2) |
| gok | 58 | 10 | 36 | 104 | 55,8 % (46,2–64,9) | 60,6 % | 65,4 % (55,8–73,8) |
| totaal | 146 | 14 | 54 | 214 | 68,2 % (61,7–74,1) | 71,5 % | 74,8 % (68,5–80,1) |

Tussen haakjes staat het 95 %-Wilson-interval. Bij deels = 0,5 is er geen: dan is de score geen telling van juiste items. De intervallen van `zeker` en `gok` overlappen niet.

Hoe onzekerder het voorstel, hoe vaker de parafrase herschreven werd. Het verschil tussen `zeker` (10 + 3 van 71) en `onzeker` of `gok` (44 + 11 van 143) is significant (χ²-toets op herschreven of deels tegenover behouden, p = 0,003).

### Voorbeelden van onenigheid

**Type.** "Te veel pannen op het dak" en "Vuile boter, vuile vis" stonden als `gezegde` en zijn `spreekwoord` geworden. Ze vallen onder afspraak 1: een vaste spreuk met een boodschap, ook zonder werkwoord.

**Betekenis, herschreven.** De voorstellen lazen het beeld vaak te letterlijk of te algemeen.

| Item | Voorstel | Nagekeken |
|---|---|---|
| De drempel is glad | Een gevaarlijke situatie; je kunt makkelijk uitglijden. | Er komt veel bezoek. |
| De grote kaars gaat uit | De belangrijkste persoon of steun valt weg. | De zon gaat onder. |
| Wat was hij op zijn paardje | Wat was hij blij of trots. | Wat was hij boos. |
| Bijl en blok zijn behouden | Het belangrijkste is gered. | Moeder en kind hebben de bevalling overleefd. |

**Betekenis, deels.**

| Item | Voorstel | Nagekeken | Verschil |
|---|---|---|---|
| Kap en keuvel | Het hele religieuze uiterlijk; alles wat erbij hoort. | Alles. | nagekeken is ruimer |
| De raven zullen het uitbrengen | Het komt toch altijd uit. | De waarheid zal steeds uitkomen. | nagekeken is specifieker |

### Waarom items verwijderd worden

61 van de 235 items krijgen de status `verwijderen`:

| Reden | Aantal | Voorbeelden |
|---|---|---|
| Te weinig of geen bronnen (vaak maar één) | 26 | Visnamig; Van aver tot aver; Je zus (geen bronnen) |
| Alleen een letterlijke betekenis, geen figuurlijke | 12 | Morgen gaat het beter; Niets te halen; Platvis eet je met de ramen open en rondvis met de ramen dicht |
| Bronnen geven tegenstrijdige betekenissen | 7 | Tel uit je winst; Genoeg ligt op het kerkhof |
| Bijbelse verwijzing, geen algemeen spreekwoord | 3 | Kan uit Nazareth iets goeds komen?; Een kind van Laban |
| Ironische opmerking | 2 | Menen ligt dicht bij Kortrijk (maar verre van Waregem) |
| Stereotypen of nationalisme, die het model niet mag versterken | 2 | Twee joden weten wat een bril kost; Vliegt de blauwvoet storm op zee |
| Overig: dialect, uit een liedje, onduidelijke of onvolledige vorm, variant van een ander item, geen uitdrukking, verwijst naar een ding of persoon | 9 | Mejen kan geen paard al lopende beslaan; Een ei is geen ei…; Van de gaffel in de greep (eigenlijk "… vallen"); Iemand die behoorlijk kan uitpakken; Gevulde heer (een koek) |

Van de 174 items met status `klaar` zijn er 150 een `spreekwoord`. Op één na staan die met hun nagekeken parafrase in `data/interim/spreekwoorden.jsonl` (veld `nagekeken: true`): "De raven zullen het uitbrengen" is weggelaten als dubbel van "De kraaien zullen het uitbrengen". Omdat de uiteindelijke dataset alleen spreekwoorden bevat, vallen de 24 `gezegden` er ook uit.

### Tweede parafrase door een collega

In de annotatiedataset staat in de kolom "parafrase 2" ook een nieuwe parafrase die een collega schreef. Die controle is pro forma uitgevoerd, omdat de opdracht een tweede annotator vraagt. Inhoudelijk was ze niet nuttig. We willen nagaan hoe goed Claude (Opus 5.5) de betekenis van een spreekwoord weergeeft, en daarvoor moet de vergelijking tussen mijn nagekeken parafrase en het voorstel van Claude gemaakt worden. Die vergelijking gebeurt al voor de 214 items hierboven (rijen 2–215 van de annotatiedataset).

## Invoerteksten: samenstelling van de splits en controle

### Samenstelling

De invoerteksten zijn geschreven door Claude (Opus 5.5). Elke tekst is geschreven rond één doelspreekwoord uit het lexicon, met deze regels:

- 4 of 5 zinnen, tussen 30 en 130 woorden;
- in de ik-vorm van een van 8 persona's (student, ouder, verpleegkundige, ondernemer, gepensioneerde, leerkracht, bouwvakker, kantoormedewerker), over een vrij gekozen onderwerp;
- het doelspreekwoord staat niet in de tekst, en de tekst gebruikt letterlijke taal, zonder andere uitdrukkingen;
- meestal 4 teksten per doelspreekwoord, elk met een andere persona.

Zo ontstond een pool van 1323 teksten. Met seed 20261118 zijn er willekeurig 1300 over de splits verdeeld (`scripts/build_splits_claude.py`, `configs/texts_claude.yaml`): 1000 train, 100 dev en 200 test. Elke tekst staat in precies één split, maar een doelspreekwoord kan in meer splits voorkomen: alle 162 doelspreekwoorden van test komen ook in train voor, in een andere tekst. De test meet dus of het model bekende spreekwoorden in een nieuwe situatie herkent, niet of het nieuwe spreekwoorden vindt. Per split staat het doelspreekwoord van elke tekst in `<split>_doelen.jsonl`.

### Controle van de dev-teksten

Ik heb de 100 dev-teksten met de hand gecontroleerd: past het doelspreekwoord bij de tekst? Ik heb een tekst ook afgewezen als een ander spreekwoord even goed past, omdat het doel dan niet eenduidig is.

- 75 teksten passen, 25 zijn afgewezen.
- Afwijzingspercentage: 25/100 = 25 % (95 %-Wilson-interval 17,5–34,3 %).

| Reden van afwijzing | Aantal | Voorbeeld |
|---|---|---|
| Een ander spreekwoord past even goed | 12 | Bij "Geen bericht is goed bericht" past "Geen nieuws is goed nieuws" even goed. |
| De betekenis past niet (goed) bij de tekst | 8 | "Onkruid vergaat niet" gaat over niet doodgaan, terwijl de tekst over niet ziek worden gaat. |
| Hetzelfde doelspreekwoord kwam al eerder voor in dev | 5 | "Liefde is blind" stond al bij een eerdere tekst. |
| Totaal | 25 | |

De reden per tekst staat in `dev_doelen_controle.xlsx`, in de kolom "reden afwijzing".

De grootste groep afwijzingen komt niet doordat het doelspreekwoord fout is, maar doordat een ander spreekwoord even goed past. Dat is belangrijk voor de evaluatie: het doelspreekwoord is een passend antwoord, niet het enige.
