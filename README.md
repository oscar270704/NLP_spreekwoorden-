# spreekwoord

A Dutch proverb dataset and a small LLM (Qwen2.5 + LoRA, trained with SFT and GRPO via TRL) that picks a fitting proverb for a Dutch text and the place to insert it.

Project rules are in `AGENTS.md`, and the contract between the work streams is in `docs/interface.md`.

## Final version: where everything is

| Part | Where |
|---|---|
| Annotation guidelines and pilot | `docs/annotatierichtlijnen.md`, `data/interim/annotatie/pilot/`, `scripts/make_pilot.py`, `scripts/agreement.py` |
| New annotations | `release/annotaties/`, `src/spreekwoord/annotation.py`, `scripts/build_annotation_jsonl.py` |
| Synthetic texts | `data/interim/teksten_claude/pool.jsonl`, `scripts/build_splits_claude.py`, `configs/texts_claude.yaml` |
| Dataset release | `release/`, `scripts/export_release.py`, `scripts/release_stats.py`, https://huggingface.co/datasets/OscarVanEldere/spreekwoordenrijk (CC BY 4.0) |
| SFT with LoRA, then GRPO (final model v10.2, 1.5B) | `configs/train.v10.yaml`, `scripts/run_v10.sh`, `src/spreekwoord/sft.py`, `src/spreekwoord/training.py`, `src/spreekwoord/reward.py`, `src/spreekwoord/choice.py` |
| Larger model (v11, 3B) | `configs/train.v11.yaml`, `scripts/run_v11.sh` |
| Baselines + uncertainty (test set, paired bootstrap, 10 000 resamples, 95 %) | `results/README.md`, `results/runs/*/test.*.json`, `results/runs/*/generations-*/` |

Reproduce the numbers of the data part: `python scripts/export_release.py && python scripts/release_stats.py`.

The section "How it works" below describes the original design (v1: rewriting the whole text). From v10 on the model only chooses one of three retrieved proverbs and a place; see "Run v10" under Reproduction.

## How it works

The project uses two kinds of input data. The lexicon contains Dutch proverbs and idioms with their meanings, and retrieval, the matcher and the reward all use it. The forms are scraped from woorden.org, which has no open licence, so the data may not be published without permission; see `docs/sources.md` for the full citation. The meanings are for now unreviewed suggestions from Claude, in the draft `data/interim/lexicon_draft.jsonl`. The input texts are ordinary Dutch texts generated automatically by Fietje 2 Chat, a 2.7-billion-parameter Dutch LLM, because no labelled pairs of texts and rewrites are needed. By default, we generate 1000 train, 100 dev and 200 test texts, with [INPUT: final numbers if you change them].

Each prompt combines a randomly chosen persona, topic, writing style and length of 2 to 5 sentences, and asks for literal language without proverbs, so the model has something to rewrite. Train, dev and test use different topics, so dev and test measure subjects the model didn't see in training. Texts that are cut off, not Dutch, nearly duplicates, or that contain a lexicon proverb or text-generator commentary are rejected. Valid texts are stored with `text_id`, `text`, `persona_id`, `topic` and `split`, while `configs/data_sources.yaml` records their source and licence (`cc-by-nc-4.0`, so no commercial use).

The rewriting model is Qwen2.5-0.5B-Instruct, a small LLM that rewrites a whole text at once, using as many fitting proverbs as it can while keeping the meaning. For each text, retrieval uses embeddings to pick up to 8 proverbs whose meanings best match it, and the text and those candidates go into the prompt.

There are no target rewrites to copy, so we train with GRPO, a reinforcement learning method: the model writes 8 rewrites per text, and those scoring above the group's average become more likely. The reward checks whether the meaning stayed the same, whether the proverbs fit the source, and whether they replace source wording, with penalties for repeats, too many proverbs and bad length. Because meaning multiplies the proverb credit and base score, proverbs can't make up for lost meaning.

We train with LoRA, which freezes the base model and updates only a small adapter, saving GPU memory and checkpoint space on Colab and leaving the untrained model as a clean baseline. After training, the model generates rewrites for the test texts without using the reward, and we compare it with that baseline using a bootstrap interval. We then check the reward against human ratings of at least 100 outputs, because a high reward alone doesn't prove the rewrites are good.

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

`train`, `generate` and `evaluate` refuse to run without `--smoke` while a required data source is missing, the matcher is the stub, a data path points into `tests/fixtures`, `model.revision` or `embedder.revision` is not pinned, or the git tree has uncommitted changes.

Outputs go under `outputs_dir`, in `runs/<run_name>/`: `checkpoints/`, `adapter/`, `run_meta.yaml` (one entry per training session, with its device), `log_history.json` and `generations-<adapter>/`.

### Run v8: reward and retrieval changes

Run v7 scored dev rewrites in the opposite order from the ratings (Spearman −0.29 with the ratings in
`data/interim/reward_check/`). v8 changes, all switched on through `configs/train.v8.patch.yaml` and
`scripts/make_v8_config.py`, so `configs/train.yaml` and older runs stay as they were:

- `fit.method: nli` and a `faithfulness` term (per-sentence NLI) instead of whole-text embeddings alone;
- `integration.mode: placement`: a proverb no longer has to replace source words, which taught v7 to delete sentences;
- overlapping matches count once, `lexicon_filter` leaves out one-word forms and listed ids, and `form` penalises repeats, loops, "a/b" forms and cut-off text;
- retrieval reranks candidates by NLI fit, caps how often one proverb is a candidate, and the prompt shows one readable form;
- `train_data` drops generator commentary and texts without a fitting candidate from the train split;
- `run.py reward-check` (reward against ratings, as a gate before training) and `run.py audit-lexicon`.

`STAPPENPLAN.md` lists what to check, in order; `scripts/run_all.sh <stage>` runs each stage.

```bash
uv run python scripts/make_v8_config.py            # -> configs/train.v8.yaml
uv run python run.py reward-check --config configs/train.v8.yaml \
  --generations data/interim/reward_check/dev_v7_generations.jsonl \
  --ratings data/interim/reward_check/dev_v7_claude_ratings.csv --min-spearman 0.5
uv run python run.py audit-lexicon --config configs/train.v8.yaml
```

### Run v10: short answer, shuffled candidates, SFT then GRPO

`configs/train.v10.patch.yaml` on top of the v8 and v9 patches (`reward.mode: choice`,
`spreekwoord/choice.py`, `spreekwoord/sft.py`). The policy answers in two lines
(`Spreekwoord: 2` / `Plek: achteraan`, or `Spreekwoord: geen`) and code inserts the proverb, so every
readable answer is a valid text. Candidates are shuffled per text, fit counts relative to the best
candidate of the text, a quarter of the train texts get a decoy the judge rated as not fitting, and
the place comes from a rule on four places (not calibrated against people). An SFT warm-up with
LoRA on the best choices from the tables comes before GRPO, which continues on that adapter.

```bash
bash scripts/run_v10.sh config     # configs/train.v10.yaml, committed
bash scripts/run_v10.sh baseline   # table baseline and "always candidate 1" on dev, no model
bash scripts/run_v10.sh smoke
bash scripts/run_v10.sh train      # SFT (skipped when done) and GRPO, per seed in SEEDS (default 13)
bash scripts/run_v10.sh eval       # adapter, base model, compared with both baselines
```

In the training log, `choice/unparsed` should drop to about 0, `choice/first_candidate` should stay
near 1/3 (no position bias), and `choice/best_fit` and `choice/matches_best` should rise.
`dev.report.json` has the same shares under `choice`.

### Lexicon

```bash
uv run python run.py build-lexicon
```

This builds `data/interim/lexicon_draft.jsonl` from Person A's files, as set in `configs/lexicon.yaml`:

| Setting | Default | Options |
|---|---|---|
| `files` | `spreekwoorden.jsonl` on, `spreekwoorden_gezegden_onzeker.jsonl` off | Set a file to `true` to include it |
| `meanings` | `[zeker]` | Any of `zeker`, `onzeker`, `gok` |

A meaning that differs from its suggestion in `paraphrase_suggestions.jsonl` was edited by hand and is always kept. After a change, run the command again and commit the result.

Once the meanings are checked, people copy the file to `data/gold/lexicon.jsonl`; then set `lexicon` to that path in `configs/paths.yaml` and `configs/paths.colab.yaml`. Real runs warn for as long as they use the draft, and results from it must say so.

`find_proverbs` (`src/spreekwoord/matcher.py`) ignores capitals and accents, and handles alternatives, optional parts, placeholders and verbs that are conjugated or moved. It cannot tell literal from figurative use.

### Training seeds and metric validation

`--seed N` on `train` and `generate` makes another run, `<run_name>-seed<N>`, with everything else the same. The configured seed keeps the plain run name. `seeds-summary` reports the spread over seeds of each model-minus-baseline difference from `compare`.

`rating-sheet` picks outputs from several evaluated generations files, spread over low, middle and high reward, and writes one blind CSV per rater (`;`-separated, for Excel), `INSTRUCTIES.md` and a separate `key.json`. Each text appears once, and raters never see the model, seed or reward. `validate-metric` reads the filled sheets and reports Spearman correlations with bootstrap intervals, weighted kappa between raters, human scores per model, precision above the reward threshold set when the sheets were made, and the largest disagreements.

### Input texts

The split files now hold texts written by Claude (`claude-opus-5-5`): 4 or 5 sentences, each around one target proverb from the lexicon, built with `python scripts/build_splits_claude.py` from `configs/texts_claude.yaml` (1000 train, 100 dev, 200 test; targets in `<split>_doelen.jsonl`). The older generator: `generate-texts` writes all three split files with a small Dutch LLM, set in `configs/generate_texts.yaml`. Topics differ per split, and texts that are cut off, not Dutch, near-duplicates or contain a lexicon proverb are rejected. All data sources are recorded in `configs/data_sources.yaml`; fill in `lexicon` there before real runs.

```bash
uv run python run.py generate-texts --smoke   # a few texts under outputs; split files stay untouched
uv run python run.py generate-texts           # needs a pinned model.revision and a clean git tree
```

On Colab, output goes to Drive in `generated_texts/` and also to the split files in `/content`, which disappear with the runtime. Copy the three files from Drive to `data/interim/splits/` in your checkout, then commit them. The default model has licence cc-by-nc-4.0, which does not allow commercial use.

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
