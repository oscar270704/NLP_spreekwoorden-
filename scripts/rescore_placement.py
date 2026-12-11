#!/usr/bin/env python3
"""Rescore existing generations with the reward of a config, to see what a reward change does
before training on it. Dev only (AGENTS.md rule 4); nothing is written.

    uv run python scripts/rescore_placement.py --config configs/train.v8.yaml \
        outputs/runs/qwen2.5-1.5b-grpo-v8-final/generations-adapter/dev.jsonl \
        outputs/runs/qwen2.5-1.5b-grpo-v8-final/generations-base/dev.jsonl

Per file: mean total and integration, and how the added proverbs are placed:
  glued         stuck onto an unchanged source sentence with a comma or dash
  worked_in     in a sentence that keeps source content words
  own_sentence  a sentence of its own (replaced: it took the place of the closest source sentence)
Plus `copied`: the completion starts with the source text word for word.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO / "configs" / "train.v8.yaml"))
    parser.add_argument("generations", nargs="+")
    args = parser.parse_args(argv)

    from spreekwoord.config import load_train_config
    from spreekwoord.evaluation import score_rows
    from spreekwoord.reward import build_resources

    config = load_train_config(args.config)
    resources = build_resources(config)
    print("integration:", json.dumps(config["reward"]["integration"]))
    for path in map(Path, args.generations):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        scored = score_rows(rows, config, resources)
        kinds = Counter()
        for s in scored:
            replaced = s["detail"].get("replaced_sentences") or {}
            for pid, kind in (s["detail"].get("placement") or {}).items():
                kinds[f"{kind} (replaced)" if pid in replaced else kind] += 1
        copied = sum(r["completion"].strip().startswith(r["source_text"].strip()) for r in rows)
        with_proverb = [s for s in scored if s["detail"]["new_ids"]]
        print(f"\n{path}  n={len(rows)}")
        print(f"  total        {mean(s['total'] for s in scored):.3f}")
        print(f"  integration  {mean(s['integration'] for s in with_proverb):.3f} (texts with a new proverb: {len(with_proverb)})")
        print(f"  copied       {copied}/{len(rows)}")
        for kind, n in kinds.most_common():
            print(f"  {kind:<24}{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
