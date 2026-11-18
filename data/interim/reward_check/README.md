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

## Beslissing run v8 (poort 0,4)

Run v8 is getraind zonder menselijke totaalscore vooraf. De reward-check haalde Spearman 0,41
(interval 0,23-0,56) tegen de Claude-beoordelingen hierboven, onder de geplande poort van 0,5.
We hebben bewust doorgetraind met de poort op 0,4. De validatie die telt is de menselijke
beoordeling van de nieuwe uitvoer (rating-sheet en validate-metric, twee beoordelaars).
