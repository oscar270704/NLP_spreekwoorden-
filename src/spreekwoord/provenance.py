"""The repo-wide record of where data comes from: configs/data_sources.yaml."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from spreekwoord.paths import REPO_ROOT

DATA_SOURCES = REPO_ROOT / "configs" / "data_sources.yaml"


def load_data_sources(path: Path = DATA_SOURCES) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def data_source_problems(sources: dict[str, Any]) -> list[str]:
    required = {"lexicon": ("site", "url", "licence"), "input_texts": ("generator", "model", "licence")}
    return [
        f"configs/data_sources.yaml: {section}.{field} is empty"
        for section, fields in required.items()
        for field in fields
        if not (sources.get(section) or {}).get(field)
    ]
