#!/usr/bin/env bash
# Run v8 from start to finish, one stage at a time:
#
#   bash scripts/run_all.sh <stage>      stages: setup config judge check smoke train eval rate validate final
#   bash scripts/run_all.sh all-dev      setup .. eval, stops before the human rating
#
# On Colab: export SPREEKWOORD_PATHS=configs/paths.colab.yaml first, in the same %%bash cell.
# Settings: CONFIG (default configs/train.v8.yaml), MIN_SPEARMAN (default 0.5; "none" = report only), SEEDS (default "13 14 15"),
# MIN_GOAL (share of dev targets that must be among the candidates, e.g. 0.3; default: report only),
# PER_SOURCE (default 24: 4 sources x 24 = 96 of the 100 dev texts, each rated once), WITH_PROMPT=1.
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${CONFIG:-configs/train.v8.yaml}"
MIN_SPEARMAN="${MIN_SPEARMAN:-0.5}"
SEEDS="${SEEDS:-13 14 15}"
CHECK_DIR="data/interim/reward_check"
PY="uv run python"

value() {  # value <python expression using `config` and `paths`>
  $PY - "$CONFIG" "$1" <<'EOF'
import sys
from spreekwoord.config import load_train_config
from spreekwoord.paths import load_paths
config, paths = load_train_config(sys.argv[1]), load_paths()
print(eval(sys.argv[2]))
EOF
}

require_clean_git() {
  if [ -n "$(git status --porcelain)" ]; then
    echo "Commit first: real runs refuse a dirty git tree (results must be traceable)." >&2
    git status --short >&2
    exit 1
  fi
}

commit_table() {  # judge-fit adds rows to a tracked file; real runs need a clean tree
  git add data/interim/fit_table/
  git diff --cached --quiet || git commit -q -m "Fit-tabel: oordelen voor $1"
}

stage_setup() {
  uv sync --frozen
  uv run pytest -q
}

stage_config() {
  $PY scripts/make_v8_config.py --pin-revisions ${WITH_PROMPT:+--with-prompt}
  if [ "$(value 'all((x or {"revision": 1}).get("revision") for x in (config.get("nli"), config.get("fit_judge"), config["retrieval"].get("embedder")))')" != "True" ]; then
    echo "A revision in configs/train.v8.patch.yaml is not pinned; see the NOTE above." >&2
    exit 1
  fi
}

stage_judge() {
  # Fit of every (text, candidate) pair, judged once by fit_judge; resumes where it stopped.
  $PY run.py judge-fit --config "$CONFIG" --generations "$CHECK_DIR/dev_v7_generations.jsonl"
  commit_table "$CHECK_DIR/dev_v7_generations.jsonl"
  $PY run.py judge-fit --config "$CONFIG" --split dev
  $PY run.py judge-fit --config "$CONFIG" --split train
}

stage_check() {
  # 1. Which lexicon entries to review (changes nothing).
  $PY run.py audit-lexicon --config "$CONFIG" --scores "$CHECK_DIR/dev_v7_reward_v7.scores.jsonl"
  # 2. The gate: does the new reward rank the v7 dev rewrites like the ratings do?
  $PY run.py reward-check --config "$CONFIG" \
    --generations "$CHECK_DIR/dev_v7_generations.jsonl" \
    --ratings "$CHECK_DIR/dev_v7_claude_ratings.csv" \
    --out "$(value 'paths["outputs_dir"]')/diagnostics/reward_check_v8.json" \
    ${MIN_SPEARMAN:+$( [ "$MIN_SPEARMAN" = none ] || echo --min-spearman "$MIN_SPEARMAN" )}
  # 2b. With target proverbs (<split>_doelen.jsonl): are they found? MIN_GOAL gates on the share in the candidates.
  if [ -f "$(value 'str(paths["split_dev"].with_name("dev_doelen.jsonl"))')" ]; then
    $PY run.py goal-check --config "$CONFIG" --split dev ${MIN_GOAL:+--min-candidates "$MIN_GOAL"}
  fi
  # 3. Candidates after reranking, for inspection.
  $PY run.py retrieve --config "$CONFIG" --split dev
  $PY run.py retrieve --config "$CONFIG" --split train
}

stage_smoke() {
  $PY run.py train --config "$CONFIG" --smoke
  $PY run.py generate --config "$CONFIG" --smoke --split dev --limit 4
  run="$(value 'config["run_name"]')-smoke"
  $PY run.py evaluate --config "$CONFIG" --smoke \
    --generations "$(value 'paths["outputs_dir"]')/runs/$run/generations-adapter/dev.jsonl"
}

stage_train() {
  require_clean_git
  for seed in $SEEDS; do
    $PY run.py train --config "$CONFIG" --seed "$seed"
  done
}

run_dir() {  # run_dir <seed>
  local base out
  base="$(value 'config["run_name"]')"
  out="$(value 'paths["outputs_dir"]')/runs"
  if [ "$1" = "$(value 'config["seed"]')" ]; then echo "$out/$base"; else echo "$out/$base-seed$1"; fi
}

stage_eval() {
  require_clean_git
  for seed in $SEEDS; do
    $PY run.py generate --config "$CONFIG" --seed "$seed" --split dev
    $PY run.py judge-fit --config "$CONFIG" --generations "$(run_dir "
    commit_table "$(run_dir "$seed")/generations-adapter/dev.jsonl"
    $PY run.py evaluate --config "$CONFIG" --generations "$(run_dir "$seed")/generations-adapter/dev.jsonl"
  done
  first="$(echo $SEEDS | cut -d' ' -f1)"
  $PY run.py generate --config "$CONFIG" --seed "$first" --split dev --adapter none
  $PY run.py judge-fit --config "$CONFIG" --generations "$(run_dir "
  commit_table "$(run_dir "$first")/generations-base/dev.jsonl"
  $PY run.py evaluate --config "$CONFIG" --generations "$(run_dir "$first")/generations-base/dev.jsonl"
  for seed in $SEEDS; do
    $PY run.py compare --config "$CONFIG" \
      --baseline "$(run_dir "$first")/generations-base/dev.scores.jsonl" \
      --model "$(run_dir "$seed")/generations-adapter/dev.scores.jsonl"
  done
}

stage_rate() {
  files=()
  first="$(echo $SEEDS | cut -d' ' -f1)"
  files+=("$(run_dir "$first")/generations-base/dev.jsonl")
  for seed in $SEEDS; do files+=("$(run_dir "$seed")/generations-adapter/dev.jsonl"); done
  $PY run.py rating-sheet --config "$CONFIG" --name dev-v8 --per-source "${PER_SOURCE:-24}" --generations "${files[@]}"
  echo "Give each rater their beoordeling_<naam>.csv; run the 'validate' stage when both are back."
}

stage_validate() {
  sheets="$(value 'paths["outputs_dir"]')/validation/dev-v8"
  $PY run.py validate-metric --config "$CONFIG" --sheets "$sheets" \
    --ratings "persoonA=$sheets/beoordeling_persoonA.csv" "persoonB=$sheets/beoordeling_persoonB.csv"
}

stage_final() {
  require_clean_git
  first="$(echo $SEEDS | cut -d' ' -f1)"
  $PY run.py judge-fit --config "$CONFIG" --split test --final
  $PY run.py generate --config "$CONFIG" --seed "$first" --split test --final --adapter none
  $PY run.py judge-fit --config "$CONFIG" --generations "$(run_dir "
  commit_table "$(run_dir "$first")/generations-base/test.jsonl"
  $PY run.py evaluate --config "$CONFIG" --generations "$(run_dir "$first")/generations-base/test.jsonl"
  comparisons=()
  for seed in $SEEDS; do
    $PY run.py generate --config "$CONFIG" --seed "$seed" --split test --final
    $PY run.py judge-fit --config "$CONFIG" --generations "$(run_dir "
    commit_table "$(run_dir "$seed")/generations-adapter/test.jsonl"
    $PY run.py evaluate --config "$CONFIG" --generations "$(run_dir "$seed")/generations-adapter/test.jsonl"
    $PY run.py compare --config "$CONFIG" \
      --baseline "$(run_dir "$first")/generations-base/test.scores.jsonl" \
      --model "$(run_dir "$seed")/generations-adapter/test.scores.jsonl"
    comparisons+=("$(run_dir "$seed")/generations-adapter/test.comparison.json")
  done
  $PY run.py seeds-summary --config "$CONFIG" --comparisons "${comparisons[@]}"
}

case "${1:-}" in
  setup|config|judge|check|smoke|train|eval|rate|validate|final) "stage_$1" ;;
  all-dev) stage_setup; stage_config; stage_judge; stage_check; stage_smoke; stage_train; stage_eval; stage_rate ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
