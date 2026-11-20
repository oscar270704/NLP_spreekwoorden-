"""Person B's run.py subcommands."""
from __future__ import annotations

import subprocess
import sys

import pytest

from spreekwoord.paths import REPO_ROOT

COMMANDS = ["retrieve", "train", "generate", "evaluate", "compare", "generate-texts", "build-lexicon", "rating-sheet", "validate-metric", "seeds-summary", "reward-check", "audit-lexicon", "judge-fit", "goal-check"]


def run(*args):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "run.py"), *args], capture_output=True, text=True
    )


@pytest.mark.parametrize("command", COMMANDS)
def test_subcommand_has_help(command):
    result = run(command, "--help")
    assert result.returncode == 0, result.stderr
    assert f"run.py {command}" in result.stdout


def test_importing_run_stays_light():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import run; run.build_parser(); "
        "heavy = [m for m in ('torch', 'transformers', 'trl', 'sklearn', 'datasets') if m in sys.modules]; "
        "print(heavy)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(REPO_ROOT)], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_generate_on_test_without_final_is_refused():
    result = run("generate", "--split", "test")
    assert result.returncode != 0
    assert "--final" in result.stderr
