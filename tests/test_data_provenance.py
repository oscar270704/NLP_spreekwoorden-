"""Rule 5: every file in data/raw and data/interim has a sidecar with source and licence.

Lexicon rows carry their own source and licence, and data/gold is left to the annotators.
"""
from __future__ import annotations

import yaml

from spreekwoord.paths import DEFAULT_CONFIG, load_paths


def test_data_files_have_source_and_licence():
    paths = load_paths(DEFAULT_CONFIG)
    problems = []
    for folder in (paths["raw_dir"], paths["interim_dir"]):
        for path in folder.rglob("*"):
            if not path.is_file() or path.name == ".gitkeep" or path.name.endswith(".meta.yaml"):
                continue
            sidecar = path.with_name(path.name + ".meta.yaml")
            meta = yaml.safe_load(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
            if not (meta and meta.get("source") and meta.get("licence")):
                problems.append(str(path))
    assert not problems, f"no source or licence recorded for: {problems}"
