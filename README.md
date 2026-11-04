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

Steps are `run.py` subcommands. Settings live in `configs/train.yaml`, data locations in `configs/paths.yaml`. Each output gets a `<file>.meta.yaml` sidecar with the seed, config and git commit.

```bash
uv run python run.py --help
uv run python run.py retrieve --split dev          # candidate proverbs per text, for inspection
uv run python run.py train                         # GRPO on the train split; resumes from the last checkpoint
uv run python run.py generate --split dev          # rewrites with the trained adapter
uv run python run.py generate --split dev --adapter none   # base-model baseline
uv run python run.py evaluate --generations outputs/runs/<run_name>/generations-adapter/dev.jsonl
uv run python run.py generate --split test --final # final report only, never for tuning
uv run python run.py generate --split test --final --adapter none   # baseline on the same texts
uv run python run.py evaluate --generations outputs/runs/<run_name>/generations-adapter/test.jsonl
uv run python run.py evaluate --generations outputs/runs/<run_name>/generations-base/test.jsonl
uv run python run.py compare --baseline outputs/runs/<run_name>/generations-base/test.scores.jsonl --model outputs/runs/<run_name>/generations-adapter/test.scores.jsonl
```

`train`, `generate` and `evaluate` refuse to run without `--smoke` while the matcher is the stub, a data path points into `tests/fixtures`, `model.revision` or `embedder.revision` is not pinned, or the git tree has uncommitted changes.

Outputs go under `outputs_dir`, in `runs/<run_name>/`: `checkpoints/`, `adapter/`, `run_meta.yaml` (one entry per training session, with its device), `log_history.json` and `generations-<adapter>/`.

### Input texts

`generate-texts` writes all three split files with a small Dutch LLM, set in `configs/generate_texts.yaml`. Topics differ per split, and texts that are cut off, not Dutch, near-duplicates or contain a lexicon proverb are rejected. All data sources are recorded in `configs/data_sources.yaml`; fill in `lexicon` there before real runs.

```bash
uv run python run.py generate-texts --smoke   # a few texts under outputs; split files stay untouched
uv run python run.py generate-texts           # needs a pinned model.revision and a clean git tree
```

Add `--no-proverb-filter` if the lexicon does not exist yet. On Colab, output goes to Drive in `generated_texts/` and also to the split files in `/content`, which disappear with the runtime. Copy the three files from Drive to `data/interim/splits/` in your checkout, then commit them. The default model has licence cc-by-nc-4.0, which does not allow commercial use.

### Smoke run on a CPU laptop

`--smoke` applies the `smoke` section of `configs/train.yaml` (a few rows, two steps, short completions) and adds `-smoke` to the run name. It needs the lexicon and splits, and downloads the model once.

```bash
uv run python run.py train --smoke
uv run python run.py generate --smoke --split dev --limit 4
uv run python run.py evaluate --smoke --generations outputs/runs/<run_name>-smoke/generations-adapter/dev.jsonl
```

### Training on Google Colab

The code detects the device at run time: bf16 where the GPU supports it, fp16 on other CUDA GPUs, float32 on CPU. Colab can disconnect at any time, so outputs go to Google Drive through `configs/paths.colab.yaml`:

```python
from google.colab import drive
drive.mount("/content/drive")
```

In a notebook, each `!` line runs in its own shell, so `cd` and `export` do not carry over. Put the steps in one cell, or the outputs will not reach Drive:

```bash
%%bash
git clone -b person-b <repo url> /content/repo
cd /content/repo
pip install uv
uv sync --frozen
export SPREEKWOORD_PATHS=configs/paths.colab.yaml
uv run python run.py train        # after a disconnect, run this cell again to resume
```

A run refuses to resume with a changed config unless `--allow-config-change` is passed; the change is recorded in `run_meta.yaml`. `generate` appends batch by batch and also resumes. Never put tokens in the notebook; use Colab secrets if a gated model ever needs one.

## Estimated runtime per slow step

No slow step has been measured yet. Add a row for each one when it has been measured, never from a guess.

| Step | Command | Hardware | Measured runtime |
|---|---|---|---|
