"""The registration agents see nothing of the user's setup but LangSlice's.

Claude Code offers every user, project and plugin skill through the ``Skill`` tool, and
frontmatter ``skills`` only preloads, so an agent holding ``Skill`` sees the user's whole skill
list. Each agent therefore leaves ``Skill`` (and every agent-starting tool) out, preloads no
skill (the launch prompt holds what it needs) and omits CLAUDE.md files. Antigravity's
agent names only tools Antigravity has: an unknown name stops the agent before it starts.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
AGENTS = ROOT / "connectors" / "claude-code" / "agents"
MCP = "mcp__plugin_langslice_langslice__*"
ALLOWED = {
    "register.md": {MCP, "Bash", "Read", "Write", "Edit", "WebFetch", "WebSearch"},
}


def frontmatter(path: Path) -> dict:
    """Return the YAML frontmatter of an agent file."""
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), path
    return yaml.safe_load(text.split("---\n", 2)[1])


def test_every_agent_file_is_checked() -> None:
    assert {p.name for p in AGENTS.glob("*.md")} == set(ALLOWED)


@pytest.mark.parametrize("name", sorted(ALLOWED))
def test_agent_tools_are_exactly_langslice_s(name: str) -> None:
    tools = {t.strip() for t in frontmatter(AGENTS / name)["tools"].split(",")}
    assert tools == ALLOWED[name]


@pytest.mark.parametrize("name", sorted(ALLOWED))
def test_agent_preloads_no_skill(name: str) -> None:
    assert "skills" not in frontmatter(AGENTS / name)


@pytest.mark.parametrize("name", sorted(ALLOWED))
def test_agent_omits_claude_md(name: str) -> None:
    assert frontmatter(AGENTS / name)["omitClaudeMd"] is True


ANTIGRAVITY_AGENT = ROOT / "connectors" / "antigravity" / "agents" / "register.md"
ANTIGRAVITY_TOOLS = {
    "run_command",
    "read_file",
    "write_file",
    "edit_file",
    "search_web",
    "send_message",
}


def test_antigravity_agent_names_antigravity_s_tools() -> None:
    front = frontmatter(ANTIGRAVITY_AGENT)
    assert set(front["tools"]) == ANTIGRAVITY_TOOLS
    assert front["inheritMcp"] is True
