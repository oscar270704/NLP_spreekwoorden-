#!/usr/bin/env bash
# Run v8 met het nieuwe lexicon: van build-lexicon tot de beoordelingsbladen.
#   bash scripts/run_v8_now.sh                 alles, 3 seeds
#   SEEDS=13 bash scripts/run_v8_now.sh        eerst één seed
#   WITH_PROMPT=1 bash scripts/run_v8_now.sh   met de voorgestelde prompt uit de patch
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
export SEEDS="${SEEDS:-13 14 15}"
CONFIG=configs/train.v8.yaml
NLI_MODEL="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

step() { echo; echo "=================== $* ==================="; }
clean_tree() {
  if [ -n "$(git status --porcelain)" ]; then
    echo "De git tree is niet schoon. Commit of herstel eerst:" >&2
    git status --short >&2
    exit 1
  fi
}

step "0. Branch en schone tree"
git rev-parse --abbrev-ref HEAD
clean_tree

step "1. Installeren en GPU controleren"
uv sync --frozen
uv run python - <<'EOF'
import sys, torch
print("torch", torch.__version__, "| CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    sys.exit("GEEN GPU: torch is de CPU-build. Zet eerst de pytorch-cu132-index in pyproject.toml.")
print("GPU:", torch.cuda.get_device_name(0), "| bf16:", torch.cuda.is_bf16_supported())
if "sm_120" not in torch.cuda.get_arch_list():
    sys.exit("Deze torch-build ondersteunt de RTX 5080 (sm_120) niet.")
EOF
uv run python -c "from spreekwoord.device import detect_device; print(detect_device().as_dict())"

step "2. Nieuw lexicon bouwen uit data/interim/spreekwoorden_gezegden.jsonl"
uv run python run.py build-lexicon
uv run python - <<'EOF'
import json, collections
rows = [json.loads(l) for l in open("data/interim/lexicon_draft.jsonl", encoding="utf-8") if l.strip()]
ids = [r["proverb_id"] for r in rows]
assert len(ids) == len(set(ids)), "dubbele proverb_id in lexicon_draft.jsonl"
forms = collections.Counter(r["canonical_form"].lower() for r in rows)
print("rijen:", len(rows), "| dubbele vormen:", sum(n > 1 for n in forms.values()),
      "| vormen van 1 woord:", sum(len(r["canonical_form"].split()) == 1 for r in rows))
known = set(ids)
used = set()
for line in open("data/interim/reward_check/dev_v7_generations.jsonl", encoding="utf-8"):
    used |= set(json.loads(line)["candidate_ids"])
share = len(used & known) / len(used)
print(f"v7-kandidaat-ids die nog bestaan: {share:.0%}")
if share < 0.8:
    print("LET OP: veel ids zijn veranderd, dus de reward-check op de v7-uitvoer is minder betrouwbaar.")
EOF
uv run python - <<'EOF'
from spreekwoord.data import read_split
from spreekwoord.matching import find_proverbs
for split in ("train", "dev"):          # test blijft dicht (AGENTS.md regel 4)
    rows = read_split(split)
    n = sum(bool(find_proverbs(r["text"])) for r in rows)
    print(f"{split}: {n} van {len(rows)} teksten bevatten al een lexicon-spreekwoord")
EOF
if [ -n "$(git status --porcelain data/interim/lexicon_draft.jsonl)" ]; then
  git add data/interim/lexicon_draft.jsonl
  git commit -m "lexicon_draft opnieuw gebouwd uit het nieuwe spreekwoorden_gezegden.jsonl"
fi

step "3. Tests"
uv run pytest -q

step "4. NLI-model vastzetten en configs/train.v8.yaml maken"
SHA="$(uv run python -c "from huggingface_hub import HfApi; print(HfApi().model_info('$NLI_MODEL').sha)")"
echo "NLI-revisie: $SHA"
uv run python - "$SHA" <<'EOF'
import re, sys
path = "configs/train.v8.patch.yaml"
text = open(path, encoding="utf-8", newline="").read()
new, n = re.subn(r"(?m)^(  revision: )\S+(.*)$", lambda m: m.group(1) + sys.argv[1] + m.group(2), text, count=1)
assert n == 1, "nli.revision niet gevonden in de patch"
open(path, "w", encoding="utf-8", newline="").write(new)
EOF
uv run python scripts/make_v8_config.py ${WITH_PROMPT:+--with-prompt}
git add configs/train.v8.patch.yaml "$CONFIG"
git diff --cached --quiet || git commit -m "Run v8: NLI-revisie vastgezet, train.v8.yaml gemaakt"
clean_tree

step "5. Controles vóór training (lexicon-audit, reward-poort, kandidaten)"
CONFIG="$CONFIG" bash scripts/run_all.sh check
uv run python - <<'EOF'
import json
from spreekwoord.paths import load_paths
out = load_paths()["outputs_dir"]
for split in ("dev", "train"):
    rows = [json.loads(l) for l in open(out / "retrieval" / f"{split}.candidates.jsonl", encoding="utf-8")]
    empty = sum(not r["candidate_ids"] for r in rows)
    print(f"{split}: {empty} van {len(rows)} teksten zonder kandidaat ({empty / len(rows):.0%})")
EOF
echo "Bekijk nu outputs/diagnostics/lexicon_audit.csv en outputs/diagnostics/reward_check_v8.json."
read -r -p "Doorgaan naar de smoke run? [j/N] " ok; [ "$ok" = "j" ] || exit 0

step "6. Smoke run"
CONFIG="$CONFIG" bash scripts/run_all.sh smoke
clean_tree

step "7. Training ($SEEDS) op de GPU"
CONFIG="$CONFIG" bash scripts/run_all.sh train

step "8. Evaluatie op dev (adapters + basismodel + vergelijking)"
CONFIG="$CONFIG" bash scripts/run_all.sh eval

step "9. Blinde beoordelingsbladen"
CONFIG="$CONFIG" bash scripts/run_all.sh rate
echo
echo "KLAAR met fase 1. Laat twee mensen hun beoordeling_<naam>.csv invullen, los van elkaar,"
echo "en draai daarna: CONFIG=$CONFIG bash scripts/run_all.sh validate"
