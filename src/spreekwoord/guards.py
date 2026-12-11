"""Checks before a run that can produce results. --smoke runs skip them and are not results."""
from __future__ import annotations

from typing import Any

from spreekwoord.paths import REPO_ROOT, load_paths


def real_run_problems(config: dict[str, Any]) -> list[str]:
    from spreekwoord import matching
    from spreekwoord.provenance import data_source_problems, load_data_sources
    from spreekwoord.runmeta import git_state

    problems = data_source_problems(load_data_sources())
    if matching.find_proverbs.__module__ == "spreekwoord.matching_stub":
        problems.append("find_proverbs is still the stub; docs/interface.md forbids it for results")
    fixtures = REPO_ROOT / "tests" / "fixtures"
    for name, path in load_paths().items():
        if path.is_relative_to(fixtures):
            problems.append(f"{name} points into tests/fixtures: {path}")
    search = (config.get("retrieval") or {}).get("embedder")
    if search:
        if search.get("backend") != "transformer":
            problems.append("retrieval.embedder.backend must be 'transformer'")
        elif not search.get("revision"):
            problems.append("retrieval.embedder.revision must be pinned to a Hugging Face commit hash")
    embedder = config["embedder"]
    if embedder.get("backend") != "transformer":
        problems.append("embedder.backend must be 'transformer'; 'hashing' does not measure meaning")
    elif not embedder.get("revision"):
        problems.append("embedder.revision must be pinned to a Hugging Face commit hash")
    nli = config.get("nli")
    if nli:
        if nli.get("backend") != "transformer":
            problems.append("nli.backend must be 'transformer'; 'overlap' does not measure meaning")
        elif not nli.get("revision"):
            problems.append("nli.revision must be pinned to a Hugging Face commit hash")
    judge = config.get("fit_judge")
    if judge and not judge.get("revision"):
        problems.append("fit_judge.revision must be pinned to a Hugging Face commit hash")
    if not config["model"].get("revision"):
        problems.append("model.revision must be pinned to a Hugging Face commit hash")
    git = git_state()
    if not git["commit"]:
        problems.append(f"no git commit available: {git['error']}")
    elif git["dirty"]:
        problems.append("the git tree has uncommitted changes; commit first so results can be traced")
    return problems


def draft_lexicon_warning() -> str | None:
    lexicon = load_paths()["lexicon"]
    if lexicon.name == "lexicon_draft.jsonl":
        return f"WARNING: {lexicon.name} has unreviewed meanings. State this with any result from this run."
    return None


def require_real_run(config: dict[str, Any]) -> None:
    problems = real_run_problems(config)
    if problems:
        raise SystemExit(
            "Refusing a real run. Use --smoke for a test without results, or fix:\n- " + "\n- ".join(problems)
        )
