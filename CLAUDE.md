# Project rules

These rules apply to everyone working in this repo, human or agent.

1. Never write, edit or infer anything in `data/gold`. Those files are human annotations.
2. Never invent data, results or citations. If something fails, report it.
3. All randomness comes from a seed in the config. Log the seed, config and git commit with every output.
4. Never read the test split when tuning anything. Tuning uses the dev split only.
5. Every data source is recorded in `configs/data_sources.yaml`, with its licence. Lexicon rows also keep their own `source` and `licence`.
6. Add tests for matching and reward logic before running on real data.

## Working conventions

- Person A works on branch `person-a` (data and matcher code). Person B works on `person-b` (retrieval, reward and training code).
- Merge through a pull request reviewed by the other person.
- `docs/interface.md` is the contract between the two work streams. Change it only in a pull request of its own.
- Get data locations from `configs/paths.yaml` through `spreekwoord.paths.load_paths()`.
- Files in `tests/fixtures/` are never used for results.
