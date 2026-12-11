#!/usr/bin/env bash
# Run v11 (v10.2 with Qwen2.5-3B-Instruct instead of 1.5B), one stage at a time:
#
#   bash scripts/run_v11.sh <stage>     stages: config baseline smoke sft train eval
#
# config    configs/train.v11.yaml from train.yaml + the v8, v9, v10 and v11 patches; pins the model
# baseline  no model: best choice from the tables, candidate 1, random, random achteraan, best-fit achteraan
# smoke     a few SFT and GRPO steps and generations
# sft       SFT warm-up with LoRA on the best choices of the train texts, one per seed in SEEDS
# train     GRPO on the SFT adapter, one run per seed in SEEDS (default 13)
# eval      dev generations of the adapter and the base model, scored and compared with the baselines
# sft-eval  dev generations of the SFT adapter alone, to see what the warm-up did before GRPO
#
# Settings: SEEDS (default "13"). Test stays closed (AGENTS.md rule 4).
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="configs/train.v11.yaml"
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
  $PY scripts/make_v8_config.py --pin-revisions --patch configs/train.v8.patch.yaml --patch configs/train.v9.patch.yaml \
    --patch configs/train.v10.patch.yaml --patch configs/train.v11.patch.yaml --out "$CONFIG"
  if [ "$(value 'bool(config["model"].get("revision"))')" != "True" ]; then
    echo "model.revision is not pinned; check the network and configs/train.v11.patch.yaml." >&2
    exit 1
  fi
  if [ "$(value 'all((x or {"revision": 1}).get("revision") for x in (config.get("fit_judge"), config["retrieval"].get("embedder")))')" != "True" ]; then
    echo "A revision in configs/train.v8.patch.yaml is not pinned; run scripts/make_v8_config.py --pin-revisions first." >&2
    exit 1
  fi
  git add "$CONFIG" configs/train.v11.patch.yaml
  git diff --cached --quiet || git commit -q -m "run v11: train.v11.yaml (Qwen2.5-3B)"
}

stage_baseline() {
  require_clean_git
  dir="$(run_dir "$(value 'config["seed"]')")"
  $PY run.py table-baseline --config "$CONFIG" --split dev --policy best
  $PY run.py evaluate --config "$CONFIG" --generations "$dir/generations-table/dev.jsonl"
  for policy in first random random-end best-end; do
    $PY run.py table-baseline --config "$CONFIG" --split dev --policy "$policy"
    $PY run.py evaluate --config "$CONFIG" --generations "$dir/generations-$policy/dev.jsonl"
  done
}

stage_sft_eval() {  # dev generations of the SFT adapter alone: did the warm-up or GRPO decide?
  require_clean_git
  for seed in $SEEDS; do
    dir="$(run_dir "$seed")"
    $PY run.py generate --config "$CONFIG" --seed "$seed" --split dev --adapter "$dir/sft-adapter"
    $PY run.py evaluate --config "$CONFIG" --generations "$dir/generations-sft-adapter/dev.jsonl"
  done
}

stage_smoke() {
  $PY run.py sft --config "$CONFIG" --smoke
  $PY run.py train --config "$CONFIG" --smoke
  $PY run.py generate --config "$CONFIG" --smoke --split dev --limit 4
  run="$(value 'config["run_name"]')-smoke"
  $PY run.py evaluate --config "$CONFIG" --smoke \
    --generations "$(value 'paths["outputs_dir"]')/runs/$run/generations-adapter/dev.jsonl"
}

stage_sft() {
  require_clean_git
  for seed in $SEEDS; do
    $PY run.py sft --config "$CONFIG" --seed "$seed"
  done
}

stage_train() {
  require_clean_git
  for seed in $SEEDS; do
    $PY run.py sft --config "$CONFIG" --seed "$seed"   # does nothing when the warm-up is already there
    $PY run.py train --config "$CONFIG" --seed "$seed"
  done
}

score() {  # score <generations file>: judge what is missing, commit the table, evaluate
  $PY run.py judge-fit --config "$CONFIG" --generations "$1"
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
  base_dir="$(run_dir "$(value 'config["seed"]')")"
  for seed in $SEEDS; do
    model="$(run_dir "$seed")/generations-adapter/dev.scores.jsonl"
    $PY run.py compare --config "$CONFIG" --baseline "$(run_dir "$first")/generations-base/dev.scores.jsonl" --model "$model"
    for tag in table first random random-end best-end; do
      if [ -f "$base_dir/generations-$tag/dev.scores.jsonl" ]; then
        $PY run.py compare --config "$CONFIG" --baseline "$base_dir/generations-$tag/dev.scores.jsonl" --model "$model" \
          --out "${model%.scores.jsonl}.comparison-vs-$tag.json"
      fi
    done
  done
}

case "${1:-}" in
  config|baseline|smoke|sft|train|eval) "stage_$1" ;;
  sft-eval) stage_sft_eval ;;
  *) sed -n '2,16p' "$0"; exit 2 ;;
esac
