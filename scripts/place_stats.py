#!/usr/bin/env python3
"""How the place judge rates the places, for the texts and candidates of a generations file
(e.g. generations-table/dev.jsonl). Dev only; nothing is written.

    uv run python scripts/place_stats.py --config configs/train.v9.yaml \
        outputs/runs/qwen2.5-1.5b-grpo-v9/generations-table/dev.jsonl

Per kind of place (vooraan, tussen twee zinnen, achteraan, vervangt de laatste zin, vervangt een
andere zin): the mean judge score (1-5), and how often it is the best place of a (text, proverb),
ties shared. Then how far the best place stands above the rest: if every place gets about the same
score, the judge cannot tell places apart and the place part of the reward carries no signal.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def kind(n: int, slot: str) -> str:
    index = int(slot[3:])
    if slot.startswith("rep"):
        return "vervangt de laatste zin" if index == n - 1 else "vervangt een andere zin"
    return {0: "vooraan", n: "achteraan"}.get(index, "tussen twee zinnen")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO / "configs" / "train.v9.yaml"))
    parser.add_argument("generations")
    parser.add_argument("--examples", type=int, default=3, help="texts to print with every place score")
    args = parser.parse_args(argv)

    from spreekwoord.config import load_train_config
    from spreekwoord.insertion import InsertSettings, PlaceTable, sentences, slots
    from spreekwoord.judge import place_table_path

    config = load_train_config(args.config)
    settings = InsertSettings.from_config(config["reward"])
    table = PlaceTable.load(place_table_path(config))
    rows = [json.loads(line) for line in Path(args.generations).read_text(encoding="utf-8").splitlines() if line]

    scores, wins, gaps, shown = defaultdict(list), defaultdict(float), [], 0
    for row in rows:
        source = row["source_text"]
        n = len(sentences(source))
        for pid in row["candidate_ids"]:
            judged = {s: table.get(source, pid, s) for s in slots(source, settings.allow_replace)}
            judged = {s: 1 + 4 * v for s, v in judged.items() if v is not None}  # back to 1..5
            if not judged:
                continue
            for slot, value in judged.items():
                scores[kind(n, slot)].append(value)
            top = max(judged.values())
            best = [s for s, v in judged.items() if v >= top - 1e-9]
            for slot in best:
                wins[kind(n, slot)] += 1 / len(best)
            gaps.append(top - median(judged.values()))
            if shown < args.examples:
                shown += 1
                print(f"\n{row['text_id']} {pid}: " + ", ".join(f"{s}={v:.2f}" for s, v in judged.items()))
    pairs = sum(wins.values())
    print(f"\n{int(pairs)} (tekst, spreekwoord)-paren")
    print(f"{'plek':<26}{'gem. score':>11}{'beste plek':>12}")
    for name in ("vooraan", "tussen twee zinnen", "achteraan", "vervangt de laatste zin", "vervangt een andere zin"):
        if scores[name]:
            print(f"{name:<26}{mean(scores[name]):>11.2f}{wins[name] / pairs:>12.0%}")
    print(f"\nbeste plek boven de mediaan: gemiddeld {mean(gaps):.2f} punt, mediaan {median(gaps):.2f}")
    print(f"paren waar de beste plek minder dan 0.25 boven de mediaan ligt: {mean(g < 0.25 for g in gaps):.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
