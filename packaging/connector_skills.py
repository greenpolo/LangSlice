"""Write each connector's ``register-brain`` skill from its one source.

Claude Code, Antigravity and Codex each install a plugin by copying its folder
(``connectors/<host>/``), so each folder holds its own
``skills/register-brain/SKILL.md``. They are written from one source,
``connectors/register-brain.SKILL.md.in``, whose ``{slot}`` fields are filled
from :data:`HOSTS`: what differs between the hosts is how the main session
names a plugin skill, starts the registration agent and the reviewers and opens a
picture, and the notes that hold for that host alone. Edit the source or :data:`HOSTS` and
run ``python packaging/connector_skills.py``; ``tests/repo/test_connector_skills.py``
fails while a written file differs from its source.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "connectors" / "register-brain.SKILL.md.in"

HOSTS: dict[str, dict[str, str]] = {
    "claude-code": {
        "program": "claude-code",
        "setup_skill": "langslice:setup",
        "launch": (
            "Launch one `langslice:register` subagent per agent (`role` `register`). It has "
            "LangSlice's MCP tools, plus Bash + Read + Write + Edit for scripts of its own with "
            "the LangSlice Python library (a starting transform it computes, an image it cleans, "
            "a method no tool has). Use the Agent tool with that `subagent_type`, and the agent's "
            "`model` and `effort` when it names them (otherwise it inherits this session's); send "
            "every agent's Agent call in one message so they run side by side."
        ),
        "host_notes": (
            "When a subagent finishes, the plugin copies its transcript into the `trace/` folder "
            "of each brain it opened.\n\n"
            "Shell restriction: a plugin subagent cannot limit Bash to one command. If the user "
            "wants `langslice:register` to run only LangSlice's own Python, tell them to add the "
            "permission rules from the plugin README to their settings before launching.\n\n"
            "Advisor: if you have an advisor tool, the subagents get it too, and nothing in the "
            "plugin can remove it, so a second model can shape the registration. Tell the user; "
            "if they want the subagents alone, `CLAUDE_CODE_DISABLE_ADVISOR_TOOL=1` (plugin "
            "README) and a restart of Claude Code turn it off."
        ),
        "look_with": "with Read",
        "review_launch": (
            "Launch one `langslice:review` subagent with the Agent tool, the review's `model` "
            "and `effort` when it names them (otherwise it inherits this session's),"
        ),
    },
    "antigravity": {
        "program": "antigravity",
        "setup_skill": "setup",
        "launch": (
            "Use `invoke_subagent` once per agent with `TypeName` set to `register` (`role`) and "
            "`Workspace` set to `inherit`, that agent's `prompt` at the start of its prompt, "
            "unchanged. It has LangSlice's MCP tools, plus run_command, write_file, "
            "edit_file and the web for scripts of its own with the LangSlice Python "
            "library (a starting transform it computes, an image it cleans, a method no tool "
            "has), and packages installed in its agent's own environment. The model is the "
            "user's choice: the agents inherit this session's. Without a chat, an agent runs "
            'headless, started in its agent folder: `agy -p "<its prompt>" --agent register '
            "--model MODEL --effort LEVEL --output-format stream-json`."
        ),
        "host_notes": (
            "When the session ends, the plugin copies its transcript into the `trace/` folder of "
            "each brain it opened."
        ),
        "look_with": "with read_file",
        "review_launch": (
            "Use `invoke_subagent` with `TypeName` set to `review` (`review.role`) and "
            "`Workspace` set to `inherit`,"
        ),
    },
    "codex": {
        "program": "codex",
        "setup_skill": "setup",
        "launch": (
            "Ask Codex to spawn the custom agent `register` once per agent (`role` `register`), "
            "with that agent's `prompt` as its request, unchanged, at its start. It has "
            "LangSlice's MCP tools, plus the shell for scripts of its own with the LangSlice "
            "Python library (a starting transform it computes, an image it cleans, a method no "
            "tool has)."
        ),
        "host_notes": (
            "The agent needs the LangSlice MCP server in Codex's `config.toml`; if no `langslice` "
            "MCP tools are listed, follow the `setup` skill and stop. If the user wants the agent "
            'limited further, "Sandboxing, and the gaps" in `connectors/codex/README.md` says '
            "what each agent can still do and how the sandbox and rules file restrict it."
        ),
        "look_with": "by opening them",
        "review_launch": (
            "Ask Codex to spawn the custom agent `review` (`review.role`),"
        ),
    },
}


def skill_path(host: str) -> Path:
    """Where *host*'s plugin keeps the skill."""
    return ROOT / "connectors" / host / "skills" / "register-brain" / "SKILL.md"


def render(host: str) -> str:
    """The skill as *host*'s plugin holds it."""
    return SOURCE.read_text(encoding="utf-8").format(**HOSTS[host])


def main() -> None:
    for host in HOSTS:
        skill_path(host).write_text(render(host), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
