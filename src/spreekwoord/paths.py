"""Load data locations from configs/paths.yaml, the only place they are defined."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "paths.yaml"
ENV_OVERRIDE = "SPREEKWOORD_PATHS"
REQUIRED_KEYS = frozenset(
    {
        "raw_dir",
        "interim_dir",
        "gold_dir",
        "outputs_dir",
        "lexicon",
        "split_train",
        "split_dev",
        "split_test",
    }
)


def load_paths(config: str | Path | None = None) -> dict[str, Path]:
    """Return every configured location as an absolute path.

    Order of precedence: the `config` argument, $SPREEKWOORD_PATHS, configs/paths.yaml.
    """
    source = Path(config or os.environ.get(ENV_OVERRIDE) or DEFAULT_CONFIG)
    with source.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: expected a mapping of names to paths")
    missing = REQUIRED_KEYS - raw.keys()
    if missing:
        raise ValueError(f"{source}: missing keys {sorted(missing)}")
    return {key: REPO_ROOT / value for key, value in raw.items()}
