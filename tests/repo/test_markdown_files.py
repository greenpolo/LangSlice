"""Every Markdown file in the repository is of a kind ``ALLOWED`` names (the root ``AGENTS.md``
says so); a new kind is the owner's decision, made by adding its pattern here. Each
``CLAUDE.md`` holds only ``@AGENTS.md``."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = re.compile(
    r"README\.md|CONTRIBUTING\.md|(.+/)?(CLAUDE|AGENTS)\.md|docs/.+\.md"
    r"|(connectors|packaging)/([^/]+/)?README\.md|(connectors/[^/]+/)?skills/[^/]+/SKILL\.md"
    r"|connectors/[^/]+/agents/[^/]+\.md|src/langslice/engines/ENGINES\.md"
)


def test_every_claude_file_imports_the_agents_file_beside_it() -> None:
    notes = [
        path for path in ROOT.rglob("AGENTS.md") if not {".venv", "node_modules"} & set(path.parts)
    ]
    wrong = [
        str(path.relative_to(ROOT))
        for path in notes
        if not (path.parent / "CLAUDE.md").is_file()
        or (path.parent / "CLAUDE.md").read_text(encoding="utf-8") != "@AGENTS.md\n"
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
    stray = [path for path in listed if path and not ALLOWED.fullmatch(path)]
    assert not stray, f"Markdown files of no allowed kind: {stray}: delete them, or ask the owner."
