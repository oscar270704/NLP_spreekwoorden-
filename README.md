# spreekwoord

A Dutch proverb lexicon and a small LLM, trained with GRPO via TRL, that rewrites Dutch text using fitting proverbs while preserving meaning.

Project rules are in `AGENTS.md`, and the contract between the work streams is in `docs/interface.md`.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 to 3.13.

```bash
uv sync --frozen
uv run pytest
mkdir -p data/gold   # git does not track empty folders, and nothing is written here automatically
```

`pyproject.toml` and `uv.lock` are the source of truth. `requirements.txt` is generated from them for pip users, including the dev tools, and is never edited by hand:

```bash
uv export --frozen --all-groups --no-hashes --no-emit-project -o requirements.txt
```

## Reproduction

There is nothing to reproduce yet: no pipeline steps exist. Each step will be added here as a `run.py` subcommand, in order.

```bash
uv run python run.py --help
```

## Estimated runtime per slow step

No slow steps exist yet. Add a row for each one when it has been measured, never from a guess.

| Step | Command | Hardware | Measured runtime |
|---|---|---|---|
