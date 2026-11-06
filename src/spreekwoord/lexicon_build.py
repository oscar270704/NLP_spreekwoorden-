"""Build the draft lexicon from the scraped forms and the paraphrase suggestions.

Settings live in configs/lexicon.yaml. Nothing is written to data/gold: this file is a draft until
people have checked the meanings.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from spreekwoord.paths import REPO_ROOT
from spreekwoord.schema import validate_lexicon_entry

DEFAULT_LEXICON_CONFIG = REPO_ROOT / "configs" / "lexicon.yaml"
ALLOWED_LEVELS = {"zeker", "onzeker"}


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_lexicon(config_path: str | Path | None = None) -> dict[str, Any]:
    with Path(config_path or DEFAULT_LEXICON_CONFIG).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    levels = set(config["use_suggestions"] or [])
    if not levels <= ALLOWED_LEVELS:
        raise ValueError(f"use_suggestions may only contain {sorted(ALLOWED_LEVELS)}, got {sorted(levels)}")
    output = _resolve(config["output"])
    if "gold" in output.parts:
        raise ValueError("this draft may not be written to data/gold; people copy it there after review")

    suggestions = {row["proverb_id"]: row for row in _read_jsonl(_resolve(config["suggestions"]))}
    rows, counts = [], Counter()
    for proverb in _read_jsonl(_resolve(config["proverbs"])):
        suggestion = suggestions.get(proverb["proverb_id"], {})
        source = proverb["source"]
        if proverb.get("paraphrase"):
            paraphrase = proverb["paraphrase"]
            counts["by_hand"] += 1
        elif suggestion.get("zekerheid") in levels and suggestion.get("paraphrase_suggestion"):
            paraphrase = suggestion["paraphrase_suggestion"]
            source = f"{source}; {config['suggestion_note']} ({suggestion['zekerheid']})"
            counts[f"suggestion_{suggestion['zekerheid']}"] += 1
        else:
            counts["left_out"] += 1
            continue
        row = {
            "proverb_id": proverb["proverb_id"],
            "canonical_form": proverb["canonical_form"],
            "variants": [],
            "paraphrase": paraphrase,
            "type": proverb.get("type") or config["default_type"],
            "bekendheid": None,
            "regio": None,
            "source": source,
            "licence": config["licence"],
        }
        validate_lexicon_entry(row)
        rows.append(row)
    if not rows:
        raise ValueError("no proverb has a usable meaning with these settings")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    temporary.replace(output)
    return {"output": str(output), "rows": len(rows), **dict(sorted(counts.items()))}
