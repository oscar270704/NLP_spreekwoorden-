#!/usr/bin/env bash
# Run v9 (reward mode insert), one stage at a time:
#
#   bash scripts/run_v9.sh <stage>     stages: config judge baseline smoke train eval
#
# config    configs/train.v9.yaml from train.yaml + the v8 patch + the v9 patch
# judge     place of every candidate in every dev and train text, judged once (resumes); committed
# baseline  no model: the best (proverb, place) from the tables, scored like a model
# smoke     a few training steps and generations
# train     GRPO, one run per seed in SEEDS (default 13)
# eval      dev generations of the adapter and the base model, scored and compared with both baselines
#
# Settings: SEEDS (default "13"). Test stays closed (AGENTS.md rule 4).
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="configs/train.v9.yaml"
SEEDS="${SEEDS:-13}"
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

commit_tables() {  # the judge appends to the fit and place tables; commit them so the tree stays clean
  local interim
  interim="$(value 'paths["interim_dir"]')"
  git add "$interim/fit_table" "$interim/place_table" 2>/dev/null || true
  git diff --cached --quiet || git commit -q -m "fit- en plaatstabel aangevuld ($1)"
}

run_dir() {  # run_dir <seed>
  local base out
  base="$(value 'config["run_name"]')"
  out="$(value 'paths["outputs_dir"]')/runs"
  if [ "$1" = "$(value 'config["seed"]')" ]; then echo "$out/$base"; else echo "$out/$base-seed$1"; fi
}

stage_config() {
  $PY scripts/make_v8_config.py --patch configs/train.v8.patch.yaml --patch configs/train.v9.patch.yaml --out "$CONFIG"
  if [ "$(value 'all((x or {"revision": 1}).get("revision") for x in (config.get("fit_judge"), config["retrieval"].get("embedder")))')" != "True" ]; then
    echo "A revision in configs/train.v8.patch.yaml is not pinned; run scripts/make_v8_config.py --pin-revisions first." >&2
    exit 1
  fi
  git add "$CONFIG" configs/train.v9.patch.yaml
  git diff --cached --quiet || git commit -q -m "run v9: train.v9.yaml"
}

stage_judge() {
  require_clean_git
  $PY run.py judge-place --config "$CONFIG" --split dev
  commit_tables "judge-place dev"
  $PY run.py judge-place --config "$CONFIG" --split train
  commit_tables "judge-place train"
}

stage_baseline() {
  require_clean_git
  $PY run.py table-baseline --config "$CONFIG" --split dev
  $PY run.py evaluate --config "$CONFIG" --generations "$(run_dir "$(value 'config["seed"]')")/generations-table/dev.jsonl"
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

score() {  # score <generations file>: judge what is missing, commit the tables, evaluate
  $PY run.py judge-fit --config "$CONFIG" --generations "$1"
  $PY run.py judge-place --config "$CONFIG" --generations "$1"
  commit_tables "$(basename "$(dirname "$1")")"
  $PY run.py evaluate --config "$CONFIG" --generations "$1"
}

stage_eval() {
  require_clean_git
  first="$(echo $SEEDS | cut -d' ' -f1)"
  for seed in $SEEDS; do
    $PY run.py generate --config "$CONFIG" --seed "$seed" --split dev
    score "$(run_dir "$seed")/generations-adapter/dev.jsonl"
  done
  $PY run.py generate --config "$CONFIG" --seed "$first" --split dev --adapter none
  score "$(run_dir "$first")/generations-base/dev.jsonl"
  table="$(run_dir "$(value 'config["seed"]')")/generations-table/dev.scores.jsonl"
  for seed in $SEEDS; do
    model="$(run_dir "$seed")/generations-adapter/dev.scores.jsonl"
    $PY run.py compare --config "$CONFIG" --baseline "$(run_dir "$first")/generations-base/dev.scores.jsonl" --model "$model"
    if [ -f "$table" ]; then
      # Model against the table baseline: how close it gets to the best choice the judge would make.
      $PY run.py compare --config "$CONFIG" --baseline "$table" --model "$model" \
        --out "${model%.scores.jsonl}.comparison-vs-table.json"
    fi
  done
}

case "${1:-}" in
  config|judge|baseline|smoke|train|eval) "stage_$1" ;;
  *) sed -n '2,14p' "$0"; exit 2 ;;
esac
