# Annotatierichtlijnen

Deze richtlijnen gelden voor elke annotatieronde: de pilot (30 items), de dubbele ronde (50 items) en de enkele ronde. Na elke ronde passen jullie ze aan en noteren jullie de nieuwe afspraken onderaan.

## Werkwijze

1. Label alleen. Overleg niet met je collega tot jullie allebei klaar zijn: anders lijkt de overeenstemming hoger dan ze is, en dan zegt Cohen's kappa niets meer.
2. Vul per item twee velden in: **type** en **parafrase**. Twijfel je, noteer dan in **opmerking** waarom of welke regel je toepaste.
3. Voor de betekenis mag je een woordenboek of andere bron raadplegen, maar schrijf de parafrase in je eigen woorden. Voor het type gebruik je alleen de definities hieronder: bronnen zijn het daarover vaak niet eens.
4. Je mag de vorm van een item niet aanpassen. Zie je een fout, noteer die in opmerking.

## Type

Kies precies één label.

| Label | Definitie | Voorbeeld |
|---|---|---|
| `spreekwoord` | Een vaste, volledige zin met een boodschap. De vorm en de woordvolgorde veranderen nooit. Geen vraag. | Als de kat van huis is, dansen de muizen op tafel |
| `gezegde` | Een vaste woordgroep zonder werkwoord dat je kunt vervoegen. Geen volledige zin. Ook vaste bijzinnen. | In een mum van tijd; Als puntje bij paaltje komt |
| `zegswijze` | Een vaste uitdrukking met een werkwoord waarvan je de tijd of het onderwerp kunt veranderen. | De handdoek in de ring werpen (ze hadden de handdoek al in de ring geworpen) |
| `geen` | Geen vaste Nederlandse uitdrukking: een vraag, een uitdrukking in een andere taal, een gewone omschrijving, of iets wat je niet als vaste uitdrukking herkent. | Wie weet waarom de ganzen blootsvoets gaan?; Honi soit qui mal y pense |

### Beslisvolgorde

Loop de vragen in deze volgorde af en stop bij het eerste ja.

1. Is het geen vaste Nederlandse uitdrukking, een vraag of een uitdrukking in een andere taal (ook Latijn)? Dan `geen`.
2. Is het een volledige zin met een algemene boodschap, die je altijd in dezelfde vorm zegt? Dan `spreekwoord`. Dat geldt ook voor gebiedende wijs ("Haast je langzaam") en voor spreuken zonder werkwoord ("Oost west, thuis best").
3. Is het een vaste bijzin die je niet aanpast ("Als de nood aan de man komt", "Zoals het reilt en zeilt")? Dan `gezegde`.
4. Bevat het een werkwoord dat je kunt vervoegen, ook `zijn` of `hebben`? Dan `zegswijze`. Een volledige zin die een situatie beschrijft en in een andere tijd kan staan, valt hier ook onder ("Het hek is van de dam" → "het hek was van de dam").
5. Anders `gezegde`.

### Gevallen die al besproken zijn

| Item | Label | Waarom |
|---|---|---|
| Over de puthaak getrouwd zijn | `zegswijze` | `zijn` kan vervoegd worden ("ze waren over de puthaak getrouwd") |
| Wie weet waarom de ganzen blootsvoets gaan? | `geen` | een vraag is geen spreekwoord |
| Iemand die behoorlijk kan uitpakken | `geen` | een gewone omschrijving, geen vaste uitdrukking |

*Aan te vullen door Person A: een eigen voorbeeld per label, en de twijfelgevallen uit de pilot.*

## Parafrase

- Geef de figuurlijke betekenis, niet de letterlijke: bij "Iets door de vingers zien" schrijf je "Iets toelaten wat eigenlijk niet mag", niet "door je vingers naar iets kijken".
- Eén korte zin in eenvoudig, hedendaags Nederlands (ongeveer niveau B1).
- Herhaal de beeldspraak van de uitdrukking niet, en begin niet met "Dit betekent ...".
- Neem geen uitleg letterlijk over uit een bron, ook niet van woorden.org.
- Ken je de betekenis niet, ook niet na opzoeken, schrijf dan `?` en geef bij opmerking aan waarom.
- Ook bij `zegswijze` en `geen` vul je een parafrase in als je de betekenis kent. Zo kunnen jullie die items later nog gebruiken.

## Overeenstemming

`python scripts/agreement.py` leest de twee bladen en berekent voor type:

- p_o: het aandeel items met hetzelfde label;
- p_e: de overeenstemming die je door toeval verwacht, de som over de labels van (aandeel bij A) × (aandeel bij B);
- Cohen's kappa = (p_o − p_e) / (1 − p_e).

Kappa werkt niet voor de parafrase: dat is vrije tekst, zonder vaste lijst van labels, dus er is geen toevalsniveau p_e. In de plaats daarvan beoordeelt één persoon per item of de twee parafrases dezelfde figuurlijke betekenis geven:

- `ja`: dezelfde betekenis, ook als de woorden verschillen;
- `deels`: overlappend, maar de ene is ruimer of enger, of mist een belangrijk element;
- `nee`: een andere betekenis, of een van beide is leeg of `?`.

De eerste keer maakt `agreement.py` daarvoor het blad `pilot_betekenis.xlsx` naast de annotatiebladen. Is het ingevuld, dan rapporteert het script het aandeel k/n met `ja`, en met `ja` of `deels`, elk met een 95 %-Wilson-interval:

- midden = (p + z²/2n) / (1 + z²/n), met p = k/n en z = 1,96;
- halve breedte = z / (1 + z²/n) · √(p(1 − p)/n + z²/4n²).

Met 30 items is dat interval breed: 24 van de 30 geeft 80 %, met een interval van ongeveer 63 % tot 91 %.

Rapporteer altijd ook het percentage overeenstemming. Komt één label veel vaker voor dan de andere, dan kan kappa laag uitvallen terwijl jullie het bijna altijd eens zijn.

## Afspraken na elke ronde

Noteer hier per ronde de regels die jullie samen afspraken, met een voorbeeld.

### Pilot

*Nog in te vullen na de bespreking.*
