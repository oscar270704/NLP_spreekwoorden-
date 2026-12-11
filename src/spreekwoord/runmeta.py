"""Metadata written next to every output: seed, config, git commit and environment (rule 3)."""
from __future__ import annotations

import datetime as dt
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

from spreekwoord.paths import REPO_ROOT

PACKAGES = ("torch", "transformers", "trl", "peft", "accelerate", "datasets", "scikit-learn")


def git_state(repo: Path = REPO_ROOT) -> dict[str, Any]:
    """The current commit and whether the tree has changes. Never guesses: failures are recorded."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
        branch = git("rev-parse", "--abbrev-ref", "HEAD")
    except (OSError, subprocess.SubprocessError) as error:
        detail = getattr(error, "stderr", "") or str(error)
        return {"commit": None, "dirty": None, "branch": None, "error": detail.strip() or repr(error)}
    return {"commit": commit, "dirty": dirty, "branch": branch, "error": None}


def package_versions() -> dict[str, str | None]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run_metadata(config: dict[str, Any], *, step: str, **extra: Any) -> dict[str, Any]:
    from spreekwoord.paths import load_paths
    from spreekwoord.provenance import load_data_sources

    return {
        "step": step,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": config.get("seed"),
        "config": config,
        "git": git_state(),
        "data_sources": load_data_sources(),
        "paths": {k: str(v) for k, v in load_paths().items()},
        "python": platform.python_version(),
        "packages": package_versions(),
        **extra,
    }


def sidecar_path(output: Path) -> Path:
    return output.with_name(output.name + ".meta.yaml")


def write_meta(output: Path, meta: dict[str, Any]) -> Path:
    path = sidecar_path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def read_sidecar(path: Path) -> dict[str, Any] | None:
    sidecar = sidecar_path(path)
    if not sidecar.exists():
        return None
    return yaml.safe_load(sidecar.read_text(encoding="utf-8"))
