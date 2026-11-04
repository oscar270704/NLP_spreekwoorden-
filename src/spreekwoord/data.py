"""Read split files and the lexicon from the locations in the paths config."""
from __future__ import annotations

import json
from pathlib import Path

from spreekwoord.paths import load_paths
from spreekwoord.schema import SPLIT_NAMES, validate_lexicon_entry, validate_split_row


def _read_jsonl(path: Path) -> list[tuple[int, dict]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append((number, json.loads(line)))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: invalid JSON: {error}") from error
    return rows


def split_path(name: str) -> Path:
    if name not in SPLIT_NAMES:
        raise ValueError(f"unknown split {name!r}; expected one of {sorted(SPLIT_NAMES)}")
    return load_paths()[f"split_{name}"]


def read_split(name: str) -> list[dict]:
    """Read and validate one split. Only that split's file is opened."""
    path = split_path(name)
    rows, seen = [], set()
    for number, row in _read_jsonl(path):
        try:
            validate_split_row(row)
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
        if row["split"] != name:
            raise ValueError(f"{path}:{number}: split is {row['split']!r} in the {name!r} file")
        if row["text_id"] in seen:
            raise ValueError(f"{path}:{number}: duplicate text_id {row['text_id']!r}")
        seen.add(row["text_id"])
        rows.append(row)
    return rows


def read_lexicon() -> list[dict]:
    path = load_paths()["lexicon"]
    entries, seen = [], set()
    for number, entry in _read_jsonl(path):
        try:
            validate_lexicon_entry(entry)
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
        if entry["proverb_id"] in seen:
            raise ValueError(f"{path}:{number}: duplicate proverb_id {entry['proverb_id']!r}")
        seen.add(entry["proverb_id"])
        entries.append(entry)
    return entries
