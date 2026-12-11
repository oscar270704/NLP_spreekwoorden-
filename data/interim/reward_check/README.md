# Reward check files (dev split, run v7)

Used by `run.py reward-check` to compare a reward version with ratings before training. Dev only
(AGENTS.md rule 4); nothing here comes from the test split.

| File | What it is |
|---|---|
| `dev_v7_generations.jsonl` | The 100 dev rewrites of run v7, as produced by `run.py generate` |
| `dev_v7_reward_v7.scores.jsonl` | The v7 reward components for those rewrites |
| `dev_v7_claude_ratings.csv` | Ratings of those rewrites **by Claude (an AI model), not by people** |

The ratings give three 1–5 scores per text: `herschrijving` (fluency and how the proverb is worked in),
`context` (meaning kept) and `toepasselijkheid` (proverb fits), plus a comment. `reward-check` takes
`totaal` as their sum. They were made once, before any v8 threshold was set, and one error was corrected
afterwards: dev-00062, where "een leven als een oordeel" is a real expression for loud noise.

Model ratings are a quick first check only. They are not human annotations, so they do not belong in
`data/gold` and cannot replace `rating-sheet` and `validate-metric` with two human raters. Results
that rest on them must say so.

## Beslissing run v8-final (poorten)

- **Reward-check (Spearman tegen de Claude-beoordelingen van de v7-uitvoer): alleen als rapport, geen poort.**
  Met het lexicon van person-a-teksten (alleen spreekwoorden) gebruiken 64 van de 100 v7-herschrijvingen
  een gezegde dat niet meer in het lexicon staat; die check is daarom niet meer eerlijk. Op de 36 teksten
  zonder gezegde haalt de reward 0,442, gelijk aan voor de lexiconwissel.
- **Poort: goal-check op dev, doel in de kandidaten >= 0,30 (MIN_GOAL).** Met multilingual-e5-large als
  zoek-embedder en een pool van 50 zit het doel in 64% van de pools en in 36% van de kandidaten;
  de rechter zet het doel boven 91% van de andere pool-spreekwoorden. Het doel is een passend
  spreekwoord, niet het enige: deze aandelen zijn ondergrenzen.
- De validatie die telt blijft de menselijke beoordeling van de nieuwe uitvoer (rating-sheet en
  validate-metric, twee beoordelaars).
