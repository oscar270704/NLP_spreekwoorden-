# Interface between the work streams

Person A (data and matcher) and Person B (retrieval, reward and training) build against this document. Change it only in a pull request of its own, reviewed by the other person.

## Lexicon: `data/gold/lexicon.jsonl`, and for now its draft

UTF-8 JSON Lines, one proverb per line, with exactly these fields. `data/gold/lexicon.jsonl` is written by human annotators only. Until it exists, the pipeline temporarily reads `data/interim/lexicon_draft.jsonl`, with the same fields, made by `run.py build-lexicon` from unreviewed meanings. Results from the draft must say so.

| Field | Type | Meaning |
|---|---|---|
| `proverb_id` | string, unique | Stable identifier |
| `canonical_form` | non-empty string | The proverb's standard form |
| `variants` | list of non-empty strings | Other accepted forms; may be empty |
| `paraphrase` | non-empty string | The meaning in plain Dutch |
| `type` | non-empty string | Allowed values **to be decided** |
| `bekendheid` | **to be decided** | Scale and type **to be decided** |
| `regio` | **to be decided** | Allowed values **to be decided** |
| `source` | non-empty string | Where this entry comes from |
| `licence` | non-empty string | Licence of that source |

## Matcher: `find_proverbs`

```python
from spreekwoord.matching import find_proverbs

find_proverbs(text: str) -> list[dict]
```

Each match is:

```json
{"proverb_id": "p1", "span": [9, 23], "matched_text": "..."}
```

Guarantees, enforced by `tests/test_contract_find_proverbs.py`:

- `span` is a two-item list `[start, end]` of character offsets, with `end` exclusive, and `matched_text == text[start:end]`.
- Results are sorted by `span`, and every occurrence is reported.
- No match returns `[]`, and matches never start or end inside a longer word.
- Overlapping forms of one proverb give one match, the longest. Different proverbs may overlap.
- The lexicon location is read from the paths config on every call, so an implementation must not cache across a config change.
- A missing or malformed lexicon raises an error. Non-string input raises `TypeError`.

`find_proverbs` is implemented in `matcher.py`. The exact-match stub in `matching_stub.py` remains as a reference and must not be used for results.

To test another implementation:

```bash
SPREEKWOORD_MATCHER=package.module:function uv run pytest tests/test_contract_find_proverbs.py
```

## Split files

UTF-8 JSON Lines, one text per line, with exactly these fields:

| Field | Type | Meaning |
|---|---|---|
| `text_id` | non-empty string | Stable identifier |
| `text` | non-empty string | The Dutch text |
| `persona_id` | non-empty string | Persona identifier |
| `topic` | non-empty string | Topic |
| `split` | `train`, `dev` or `test` | The split, matching the file it is in |

Each split is its own file, so tuning code can be given dev without opening test.

## Source and licence of data files

`configs/data_sources.yaml` records where all data comes from: the site behind the lexicon and the LLM behind the input texts, each with its licence. Data files need no sidecar of their own. Lexicon rows also record `source` and `licence` themselves.

## Paths: `configs/paths.yaml`

All data locations are defined here. Code calls `spreekwoord.paths.load_paths()`, which returns absolute paths and fails if a key is missing. Relative paths resolve against the repo root, and `$SPREEKWOORD_PATHS` selects another config file.

| Key | Default |
|---|---|
| `raw_dir` | `data/raw` |
| `interim_dir` | `data/interim` |
| `gold_dir` | `data/gold` |
| `outputs_dir` | `outputs` |
| `lexicon` | `data/interim/lexicon_draft.jsonl` |
| `split_train` | `data/interim/splits/train.jsonl` |
| `split_dev` | `data/interim/splits/dev.jsonl` |
| `split_test` | `data/interim/splits/test.jsonl` |

## Fixtures

`tests/fixtures/` holds a stub lexicon and stub texts, written by hand and never used for results. See its README.
