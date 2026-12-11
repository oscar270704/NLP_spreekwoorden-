#!/usr/bin/env python3
"""Add proverbs by name to an existing generations or scores file, next to their ids.

    uv run python scripts/add_proverb_names.py IN.jsonl [OUT.jsonl]

For files made before names were written (such as data/interim/reward_check/dev_v7_*.jsonl):
- `candidate_ids` gets a `candidates` list with id, form and meaning;
- a scores file (with `detail.new_ids`) gets `proverbs_used` with id, form, matched text and fit.
Forms and meanings come from the lexicon in configs/paths.yaml. Without OUT, writes IN.named.jsonl.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv=None) -> int:
    from spreekwoord.data import read_lexicon
    from spreekwoord.lexicon_filter import describe

    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(__doc__)
        return 2
    source = Path(args[0])
    target = Path(args[1]) if len(args) > 1 else source.with_name(source.name.removesuffix(".jsonl") + ".named.jsonl")
    entries = {e["proverb_id"]: e for e in read_lexicon()}
    lines = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "candidate_ids" in row:
            row["candidates"] = [describe(pid, entries) for pid in row["candidate_ids"]]
        detail = row.get("detail")
        if isinstance(detail, dict) and "new_ids" in detail:
            matched = {m["proverb_id"]: m["matched_text"] for m in row.get("matches", [])}
            fits = detail.get("fit_by_id") or {}
            row["proverbs_used"] = [
                {**describe(pid, entries), "matched_text": matched.get(pid), "fit": fits.get(pid)}
                for pid in detail["new_ids"]
            ]
        lines.append(json.dumps(row, ensure_ascii=False))
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
