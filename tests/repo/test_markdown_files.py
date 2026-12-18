"""Every Markdown file in the repository is of a kind the guide allows.

A Markdown file is written only where one of ``ALLOWED`` says so (the
root ``AGENTS.md``); a new kind is the owner's decision,
made by adding its pattern here.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

ALLOWED = (
    r"README\.md",
    r"CONTRIBUTING\.md",
    r"STYLE\.md",
    r"(.+/)?(CLAUDE|AGENTS)\.md",
    r"docs/.+\.md",
    r"(connectors|packaging|src/langslice/engines)/([^/]+/)?README\.md",
    r"(connectors/[^/]+/)?skills/[^/]+/SKILL\.md",
    r"connectors/[^/]+/agents/[^/]+\.md",
    r"src/langslice/engines/ENGINES\.md",
)


def test_every_claude_file_imports_the_agents_file_beside_it() -> None:
    notes = [
        agents
        for agents in ROOT.rglob("AGENTS.md")
        if ".venv" not in agents.parts and "node_modules" not in agents.parts
    ]
    wrong = [
        str(agents.relative_to(ROOT))
        for agents in notes
        if not (agents.parent / "CLAUDE.md").is_file()
        or (agents.parent / "CLAUDE.md").read_text(encoding="utf-8") != "@AGENTS.md\n"
    ]
    assert notes and not wrong, f"CLAUDE.md beside these is not '@AGENTS.md': {wrong}"


def test_every_markdown_file_is_of_an_allowed_kind() -> None:
    try:
        listed = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.md"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split("\n")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    allowed = re.compile("|".join(f"(?:{pattern})" for pattern in ALLOWED))
    stray = [path for path in listed if path and not allowed.fullmatch(path)]
    assert not stray, (
        f"Markdown files of no allowed kind: {stray}. Delete them, or have the "
        "owner add their kind to ALLOWED in tests/repo/test_markdown_files.py."
    )
