"""Build the draft lexicon from Person A's files of proverbs and sayings.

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
LEVELS = {"zeker", "onzeker", "gok"}


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_lexicon(config_path: str | Path | None = None) -> dict[str, Any]:
    with Path(config_path or DEFAULT_LEXICON_CONFIG).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    levels = set(config["meanings"] or [])
    if not levels <= LEVELS:
        raise ValueError(f"meanings may only contain {sorted(LEVELS)}, got {sorted(levels)}")
    files = [name for name, used in (config["files"] or {}).items() if used]
    if not files:
        raise ValueError("configs/lexicon.yaml: set at least one file under `files` to true")
    output = _resolve(config["output"])
    if "gold" in output.parts:
        raise ValueError("this draft may not be written to data/gold; people copy it there after review")

    suggestions = {row["proverb_id"]: row for row in _read_jsonl(_resolve(config["suggestions"]))}
    rows, seen, counts = [], set(), Counter()
    for name in files:
        for entry in _read_jsonl(_resolve(name)):
            proverb_id = entry["proverb_id"]
            if proverb_id in seen:
                raise ValueError(f"{proverb_id} appears in more than one lexicon file")
            seen.add(proverb_id)
            paraphrase = (entry.get("paraphrase") or "").strip()
            suggestion = suggestions.get(proverb_id, {})
            source = entry["source"]
            if not paraphrase:
                counts["left_out_no_meaning"] += 1
                continue
            if entry.get("nagekeken"):
                # Checked by a person in the annotation: kept whatever the level of the suggestion.
                counts["reviewed"] += 1
                source = f"{source}; {config.get('reviewed_note', 'betekenis nagekeken door een annotator')}"
            elif paraphrase == (suggestion.get("paraphrase_suggestion") or "").strip():
                level = suggestion.get("zekerheid")
                if level not in levels:
                    counts[f"left_out_{level}"] += 1
                    continue
                counts[f"suggestion_{level}"] += 1
                source = f"{source}; {config['suggestion_note']} ({level})"
            else:
                counts["by_hand"] += 1
            row = {
                "proverb_id": proverb_id,
                "canonical_form": entry["canonical_form"],
                "variants": entry.get("variants") or [],
                "paraphrase": paraphrase,
                "type": entry.get("type") or config["default_type"],
                "bekendheid": entry.get("bekendheid"),
                "regio": entry.get("regio"),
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
    return {"output": str(output), "files": files, "rows": len(rows), **dict(sorted(counts.items()))}
