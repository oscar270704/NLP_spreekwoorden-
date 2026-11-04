from __future__ import annotations

import subprocess
import sys

from spreekwoord.paths import REPO_ROOT


def test_no_subcommand_prints_help_and_fails():
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "run.py")], capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "usage: run.py" in result.stdout


def test_agent_rule_files_are_identical():
    assert (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8") == (
        REPO_ROOT / "CLAUDE.md"
    ).read_text(encoding="utf-8")
