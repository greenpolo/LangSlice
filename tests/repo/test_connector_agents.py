"""Each connector has the registering agent and the fresh-eyes reviewer, and they see nothing of
the user's setup but LangSlice's.

Claude Code offers every user, project and plugin skill through the ``Skill`` tool, and
frontmatter ``skills`` only preloads, so its agents list LangSlice's tools alone, preload no skill
and omit CLAUDE.md files; the reviewer reads and changes nothing. Antigravity refuses to start an
agent that lists a tool it does not have.
"""

from __future__ import annotations

from pathlib import Path

import yaml

CONNECTORS = Path(__file__).resolve().parents[2] / "connectors"
MCP = "mcp__plugin_langslice_langslice__"
CLAUDE_CODE_TOOLS = {
    "register": {f"{MCP}*", "Bash", "Read", "Write", "Edit", "WebFetch", "WebSearch"},
    "review": {*(f"{MCP}{tool}" for tool in ("start_job", "show_stack", "look", "status")), "Read"},
}
ANTIGRAVITY_TOOLS = {
    "run_command",
    "read_file",
    "write_file",
    "edit_file",
    "search_web",
    "send_message",
}


def frontmatter(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), path
    return yaml.safe_load(text.split("---\n", 2)[1])


def test_every_connector_has_the_two_agents_holding_only_langslices_tools() -> None:
    for agents in CONNECTORS.glob("*/agents"):
        assert sorted(path.stem for path in agents.iterdir()) == ["register", "review"], agents
    for name, allowed in CLAUDE_CODE_TOOLS.items():
        held = frontmatter(CONNECTORS / "claude-code" / "agents" / f"{name}.md")
        assert {tool.strip() for tool in str(held["tools"]).split(",")} == allowed
        assert "skills" not in held and held["omitClaudeMd"] is True
    listed = frontmatter(CONNECTORS / "antigravity" / "agents" / "register.md")["tools"]
    assert isinstance(listed, list) and listed and set(listed) <= ANTIGRAVITY_TOOLS
